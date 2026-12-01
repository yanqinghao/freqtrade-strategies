"""Small Telegram extension on top of the pinned, unmodified Freqtrade runtime."""

import asyncio
import logging
import re
import time
from copy import deepcopy
from datetime import datetime, timezone
from functools import partial
from html import escape
from math import isfinite

from telegram import InlineKeyboardButton
from telegram.helpers import escape_markdown
from telegram.ext import CallbackQueryHandler, CommandHandler, MessageHandler, filters
from freqtrade.enums import SignalDirection, RPCMessageType
from freqtrade.persistence import Trade, Order
from freqtrade.rpc import RPCException
from freqtrade.rpc._telegram_base import Telegram as UpstreamTelegram, authorized_only
from candle_exits import RULE_GROUPS, RULE_FIELDS, TIMEFRAMES, validate_rules, describe_rules

from freqtrade.rpc.order_management import save_stop_edit
from freqtrade.rpc.order_panel import OrderPanelMixin
from freqtrade.rpc.watch_panel import WatchPanelMixin
from freqtrade.rpc.notification_format import notice, with_time, local_time
from entry_volume import PAUSE_REASONS
from entry_targets import UNIT_FIELDS, has_units, validate_units, clear_units
from entry_risk import plan_for_entry

logger = logging.getLogger(__name__)


def entry_command(request):
    """Round-trip stored parameters without rounding prices or inventing omitted SL/TP."""

    def numeric(value):
        return (
            str(int(value))
            if float(value).is_integer() and abs(value) < 1e16
            else repr(float(value))
        )

    parts = [
        f"/force{request['direction']}",
        request['pair'],
        numeric(request['size']),
        numeric(request['leverage']),
    ]
    for field, name in (('stop_loss', 'sl'), ('entry_price', 'price')):
        if field in request and not (
            field == 'stop_loss' and any(k in request for k in ('loss', 'sl_pct'))
        ):
            parts.append(f'{name}={numeric(request[field])}')
    for name in UNIT_FIELDS:
        if name in request:
            value = request[name]
            parts.append(
                name
                + '='
                + (
                    ','.join(numeric(v) for v in value)
                    if isinstance(value, list)
                    else numeric(value)
                )
            )
    if request.get('exit_points') and not any(k in request for k in ('profit', 'tp_pct')):
        parts.append('tp=' + ','.join(numeric(value) for value in request['exit_points']))
    if 'ttl_seconds' in request:
        parts.append(f"ttl={request['ttl_seconds'] // 60}m")
    for key, group in RULE_GROUPS.items():
        if key not in request:
            continue
        if request[key] is None:
            parts.append(f'{key}=off')
        else:
            for field in group:
                value = request[field] if field.endswith('_tf') else numeric(request[field])
                parts.append(f'{field}={value}')
    return ' '.join(parts)


def request_html(text):
    return '\n'.join(
        f'<code>{escape(line)}</code>'
        if line.startswith(('/forcelong ', '/forceshort ', '/preview '))
        else escape(line)
        for line in text.splitlines()
    )


def normalize_pair(value):
    value = value.upper()
    if '/' not in value:
        value = value[:-4] if value.endswith('USDT') else value
        value += '/USDT'
    if ':' not in value:
        value += ':USDT'
    return value


def positive(value, name):
    number = float(value)
    if not isfinite(number) or number <= 0:
        raise ValueError(f'{name} 必须是有限正数')
    return number


def ttl_seconds(value):
    match = re.fullmatch(r'([1-9]\d*)(m|h|d)', value.lower())
    if not match:
        raise ValueError('ttl 请使用整数分钟/小时/天，例如 30m、4h、1d')
    seconds = int(match[1]) * {'m': 60, 'h': 3600, 'd': 86400}[match[2]]
    if not 60 <= seconds <= 5 * 86400:
        raise ValueError('ttl 范围为1分钟至5天')
    return seconds


def entry_usage(direction):
    short = direction == 'short'
    command = '/forceshort' if short else '/forcelong'
    example = (
        '/forceshort BTC 10 3 sl=80000 price=78000 tp=77000,76000,74000 '
        'soft_sl=78850 soft_tf=4h extend_trigger=75000 extend_tp3=72000 extend_tf=4h'
        if short
        else '/forcelong BTC 10 3 sl=76000 price=78000 tp=79000,80000,82000 '
        'soft_sl=77000 soft_tf=4h extend_trigger=81000 extend_tp3=84000 extend_tf=4h'
    )
    return (
        f"{'做空' if short else '做多'}开仓用法（仅说明，本次未下单）\n"
        f'{command} <币种> <保证金USDT> <杠杆> sl=<硬止损> '
        '[price=<限价>] [ttl=24h] [tp=<TP1,TP2,TP3>]\n'
        '不填price为市价；ttl仅用于限价单。已有同向持仓时为加仓。\n\n'
        '新开仓SL任选：sl=价格 / loss=亏损USDT / sl_pct=币价逆向百分比。\n'
        'TP任选：tp=价格列表 / profit=原始完整仓位净浮盈USDT列表 / tp_pct=币价顺向百分比列表。\n'
        '每档口径不可混用；金额/幅度列表须递增，最多三档。SL与TP可用不同口径。\n'
        '金额/幅度目标按实际初始成交校准并固定，自动校准时SL只收紧；不含未来资金费和滑点。\n'
        f'{command} BTC 10 5 loss=2 profit=2,4,6\n'
        f'{command} BTC 10 5 sl_pct=1 tp_pct=1,2,3\n'
        '新参数用于新开仓；已有仓位的加仓与修改继续使用价格参数。\n\n'
        '可选软止损：soft_sl=<价格> soft_tf=4h\n'
        f"{'空单收盘价 ≥' if short else '多单收盘价 ≤'} soft_sl 时全平，盘中越线不触发；"
        '即时硬SL仍须通过价格、金额或幅度设置。\n\n'
        '可选延伸止盈：extend_trigger=<触发价> extend_tp3=<延伸目标> extend_tf=4h\n'
        f"TP2完成后，{'收盘价 ≤' if short else '收盘价 ≥'} extend_trigger 才延伸TP3，"
        '同时把即时保护推进到TP2；原TP3先触发仍退出。\n'
        '触发价须在TP2与原TP3之间，延伸目标须比原TP3更远。\n'
        '两组参数可各自选填，组内须一起填写；周期支持15m、1h、4h、1d。\n\n'
        '完整示例（价格仅演示格式，请替换后使用）：\n'
        f'{example}\n'
        f"先检查风险可把开头改成 /preview {direction}；预览不会下单。"
    )


def parse_entry(args, direction):
    if len(args) < 3:
        raise ValueError(entry_usage(direction))
    result = {
        'pair': normalize_pair(args[0]),
        'direction': direction,
        'size': positive(args[1], '保证金'),
        'leverage': positive(args[2], '杠杆'),
    }
    if result['leverage'] < 1:
        raise ValueError('杠杆必须至少为1')
    tokens = args[3:]
    if tokens and all('=' not in t for t in tokens):
        if len(tokens) not in (4, 5):
            raise ValueError('位置参数仅支持 TP1 TP2 TP3 SL [单个限价]')
        values = dict(zip(('tp1', 'tp2', 'tp3', 'sl', 'price'), tokens))
    else:
        values = {}
        for token in tokens:
            if '=' not in token:
                raise ValueError('请使用 key=value 参数')
            key, value = token.split('=', 1)
            if (
                key
                not in ('sl', 'price', 'tp', 'tp1', 'tp2', 'tp3', 'ttl', *UNIT_FIELDS, *RULE_FIELDS)
                or key in values
            ):
                raise ValueError(f'不支持或重复的参数：{key}；不支持自动分段入场')
            values[key] = value
    if sum(k in values for k in ('sl', 'loss', 'sl_pct')) > 1:
        raise ValueError('SL只能选sl价格、loss金额、sl_pct幅度中的一种')
    price_tp = any(k in values for k in ('tp', 'tp1', 'tp2', 'tp3'))
    if int(price_tp) + sum(k in values for k in ('profit', 'tp_pct')) > 1:
        raise ValueError('TP只能选价格、profit金额、tp_pct幅度中的一种')
    for name in UNIT_FIELDS:
        if name in values:
            result[name] = (
                [positive(v, name) for v in values[name].split(',')]
                if name in ('profit', 'tp_pct')
                else positive(values[name], name)
            )
    validate_units(result)
    if 'tp' in values and any(k in values for k in ('tp1', 'tp2', 'tp3')):
        raise ValueError('tp 和 tp1/tp2/tp3 不能混用')
    for key, field in (('sl', 'stop_loss'), ('price', 'entry_price')):
        if key in values:
            result[field] = positive(values[key], key)
    tps = (
        values['tp'].split(',')
        if 'tp' in values
        else [values[k] for k in ('tp1', 'tp2', 'tp3') if k in values]
    )
    if len(tps) > 3:
        raise ValueError('最多支持三个止盈点')
    if tps:
        result['exit_points'] = sorted(
            set(positive(p, 'TP') for p in tps), reverse=direction == 'short'
        )
    if 'ttl' in values and 'entry_price' not in result:
        raise ValueError('ttl 仅适用于带 price 的限价单')
    if 'entry_price' in result:
        result['ttl_seconds'] = ttl_seconds(values.get('ttl', '24h'))
    for key, group in RULE_GROUPS.items():
        if not any(field in values for field in group):
            continue
        if values.get(key) == 'off' and not any(field in values for field in group[1:]):
            result.update({field: None for field in group})
            continue
        if not all(field in values for field in group):
            raise ValueError('收盘规则参数须成组填写：' + '、'.join(group))
        if values[group[-1]] not in TIMEFRAMES:
            raise ValueError('收盘周期仅支持 15m、1h、4h、1d')
        result.update({field: positive(values[field], field) for field in group[:-1]})
        result[group[-1]] = values[group[-1]]
    return result


class Telegram(WatchPanelMixin, OrderPanelMixin, UpstreamTelegram):
    def compose_message(self, msg):
        kind = msg['type']
        if kind in (RPCMessageType.WARNING, RPCMessageType.EXCEPTION):
            title = '运行警告' if kind == RPCMessageType.WARNING else '运行异常'
            return escape_markdown(
                notice(title, summary=[msg['status']], at=datetime.now(timezone.utc))
            )
        if kind == RPCMessageType.STRATEGY_MSG:
            return escape_markdown(msg['msg'])
        return super().compose_message(msg)

    def __init__(self, rpc, config):
        self._manual_order_lock = asyncio.Lock()
        rpc._freqtrade.strategy.attach_execution_bot(rpc._freqtrade, self._execute_entry_request)
        super().__init__(rpc, config)

    def _init_keyboard(self):
        self._keyboard = [
            ['/overview', '/preview', '/request'],
            ['/orders', '/balance', '/manual'],
            ['/forcelong', '/forceshort', '/forceexit'],
            ['/setmanual', '/close', '/coo'],
            ['/watch', '/monitor', '/profit'],
            ['/help'],
        ]

    def _assistant_handlers(self):
        pause_entries = getattr(self, '_pause', None) or self._stopentry
        commands = {
            'status': self._status,
            'orders': self._orders,
            'balance': self._balance,
            'profit': self._profit,
            'start': self._start,
            'stop': self._stop,
            'stopentry': pause_entries,
            'pause': pause_entries,
            'forcelong': partial(self._force_enter, order_side=SignalDirection.LONG),
            'forceshort': partial(self._force_enter, order_side=SignalDirection.SHORT),
            'forceexit': self._force_exit,
            'fx': self._force_exit,
            'close': self._close,
            'manual': self._manual,
            'request': self._request,
            'preview': self._preview,
            'overview': self._overview,
            'setmanual': self._set_manual,
            'monitor': self._monitor,
            'watch': self._watch,
            'coo': self._cancel_open_order,
            'cancel_open_order': self._cancel_open_order,
            'order': self._order,
            'trades': self._trades,
            'performance': self._performance,
            'daily': self._daily,
            'weekly': self._weekly,
            'monthly': self._monthly,
            'count': self._count,
            'health': self._health,
            'logs': self._logs,
            'reload_config': self._reload_config,
            'show_config': self._show_config,
            'help': self._help,
            'version': self._version,
        }
        handlers = [
            CommandHandler(
                name,
                callback,
                block=name
                not in {
                    'orders',
                    'status',
                    'monitor',
                    'watch',
                    'request',
                    'preview',
                    'overview',
                    'forcelong',
                    'forceshort',
                    'setmanual',
                    'close',
                    'forceexit',
                    'fx',
                    'coo',
                    'cancel_open_order',
                },
            )
            for name, callback in commands.items()
        ]
        for name in (
            'status_table',
            'balance',
            'profit',
            'performance',
            'daily',
            'weekly',
            'monthly',
            'count',
        ):
            handlers.append(
                CallbackQueryHandler(getattr(self, '_' + name), pattern=f'^update_{name}$')
            )
        handlers.append(
            CallbackQueryHandler(
                self._preview_history, pattern=r'^preview_request:[0-9a-f]{24}$', block=False
            )
        )
        handlers.append(
            CallbackQueryHandler(self._watch_callback, pattern=r'^cw:[0-9a-f]{24}$', block=False)
        )
        handlers.append(
            CallbackQueryHandler(self._panel_callback, pattern=r'^om:[0-9a-f]{24}$', block=False)
        )
        handlers.append(
            MessageHandler(
                filters.TEXT & filters.REPLY & ~filters.COMMAND, self._panel_reply, block=False
            )
        )
        return handlers

    def _init(self):
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        self._app = self._init_telegram_app()
        for handler in self._assistant_handlers():
            self._app.add_handler(handler)
        self._loop.run_until_complete(self._startup_with_alerts())

    async def _startup_with_alerts(self):
        worker = asyncio.create_task(self._alert_worker())
        try:
            await self._startup_telegram()
        finally:
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)

    async def _alert_worker(self):
        while True:
            await asyncio.sleep(10)
            if self._app.running:
                try:
                    await self._deliver_alerts_once()
                except Exception as error:
                    logger.warning('Critical alert queue unavailable (%s)', type(error).__name__)

    async def _deliver_alerts_once(self, now=None):
        stamp = time.time() if now is None else now
        queue = self._rpc._freqtrade.strategy.alert_queue
        for row in queue.pending(now=stamp, limit=3):
            delivery_time = time.time() if now is None else now
            if not queue.is_current(row, now=delivery_time):
                continue
            message = with_time(row['message'], row['updated'])
            if stamp - row['updated'] > 60:
                command = '/watch' if row['key'].startswith('market-watch:') else '/overview'
                message += f'\n延迟送达，请用 {command} 核对当前状态。'
            try:
                await self._app.bot.send_message(
                    self._config['telegram']['chat_id'],
                    text=message,
                    parse_mode=None,
                    message_thread_id=self._config['telegram'].get('topic_id'),
                )
            except Exception as error:
                logger.warning('Critical alert remains pending (%s)', type(error).__name__)
                delay = getattr(error, 'retry_after', 60)
                if hasattr(delay, 'total_seconds'):
                    delay = delay.total_seconds()
                queue.defer(row, stamp + max(60, float(delay)))
            else:
                queue.acknowledge(row)

    async def _await_command(self, function, *args):
        from freqtrade.enums import State

        bot = self._rpc._freqtrade
        if bot.state not in (State.RUNNING, State.PAUSED):
            raise ValueError('机器人尚未处理交易，请先 /start 或 /pause')
        future = bot.strategy.submit_command(function, *args)
        wrapped = asyncio.wrap_future(future)
        try:
            return await asyncio.wait_for(asyncio.shield(wrapped), timeout=30)
        except TimeoutError:
            if future.cancel():
                raise ValueError('请求尚未执行且等待超时，已取消，可在检查 /health 后重试')
            # A running request cannot safely be retried until its status is known.
            wrapped.add_done_callback(
                lambda task: task.exception() if not task.cancelled() else None
            )
            raise RPCException('执行结果暂未确认，请先查看 /status 与 /order，勿直接重复指令')

    @authorized_only
    async def _force_exit(self, update, context):
        args = context.args or []
        if len(args) != 1 or (args[0] != 'all' and not args[0].isdigit()):
            await self._send_msg('用法：/forceexit <交易ID或all>', parse_mode=None)
            return
        try:
            result = await self._await_command(self._user_force_exit, args[0])
            await self._send_msg(result['result'], parse_mode=None)
        except (ValueError, RPCException) as exc:
            await self._send_msg(str(exc), parse_mode=None)

    def _user_force_exit(self, ident):
        controller = self._rpc._freqtrade.strategy.entry_pause
        if controller:
            for meta in controller.store.pauses():
                if ident == 'all' or str(meta.get('trade_id')) == ident:
                    controller.cancel(meta['ref'])
        return self._rpc._rpc_force_exit(ident)

    def _cancel_user_order(self, ident):
        controller = self._rpc._freqtrade.strategy.entry_pause
        if controller:
            controller.cancel_trade(ident)
        return self._rpc._rpc_cancel_open_order(ident)

    @authorized_only
    async def _cancel_open_order(self, update, context):
        args = context.args or []
        if len(args) != 1 or not args[0].isdigit():
            await self._send_msg('用法：/coo <交易ID>', parse_mode=None)
            return
        try:
            result = await self._await_command(self._cancel_user_order, int(args[0]))
            await self._send_msg(str(result), parse_mode=None)
        except (ValueError, RPCException) as exc:
            await self._send_msg(str(exc), parse_mode=None)

    @authorized_only
    async def _force_enter(self, update, context, order_side):
        request_ref = None
        try:
            request = parse_entry(context.args or [], order_side.value)
            request_ref = self._rpc._freqtrade.strategy.entry_requests.reference(
                update.effective_chat.id, update.effective_message.message_id
            )
            async with self._manual_order_lock:
                row = await self._await_command(self._execute_entry_request, request, request_ref)
            await self._send_msg(self._format_entry_request(row), parse_mode=None)
        except (ValueError, RPCException) as exc:
            suffix = f'\n请求 {request_ref}，可用 /request {request_ref} 查询。' if request_ref else ''
            await self._send_msg(str(exc) + suffix, parse_mode=None)
        except Exception as exc:
            logger.warning('Entry request unavailable (%s)', type(exc).__name__)
            ref_label = request_ref or '未建立'
            await self._send_msg(
                f'请求 {ref_label} 状态暂无法确认，请先用 /request、/status 和 /order 核实，勿直接重复下单。',
                parse_mode=None,
            )

    def _overview_snapshot(self):
        bot = self._rpc._freqtrade
        state = getattr(bot.state, 'name', str(bot.state))
        return bot.strategy.overview(state, datetime.now(timezone.utc))

    @authorized_only
    async def _overview(self, update, context):
        if context.args:
            await self._send_msg('用法：/overview，查看助手持仓、挂单、TP和止损核验快照。', parse_mode=None)
            return
        try:
            messages = await self._await_command(self._overview_snapshot)
            for message in messages:
                await self._send_msg(message, parse_mode=None)
        except (ValueError, RPCException) as error:
            await self._send_msg(str(error), parse_mode=None)
        except Exception as error:
            logger.warning('Trade overview unavailable (%s)', type(error).__name__)
            await self._send_msg('总览暂不可用，本命令未改变持仓或订单，请用 /status、/order 核对。', parse_mode=None)

    def _preview_entry(self, request):
        trade = Trade.get_trades([Trade.is_open.is_(True), Trade.pair == request['pair']]).first()
        result = self._rpc._freqtrade.strategy.preview_entry(request, trade)
        if getattr(self._rpc._freqtrade.state, 'name', '') != 'RUNNING':
            result['reasons'].append('机器人当前未允许新入场')
            result['allowed'] = False
        return result

    @staticmethod
    def _format_risk_preview(row):
        status = '本地风险预检通过' if row['allowed'] else '当前会被拦截'
        scope = '该币种加仓后' if row.get('risk_complete', True) else '已能计算部分'
        loss_text = (
            f"估算止损亏损 {row['estimated_loss']:.4f}U"
            if row['estimated_loss'] is not None
            else '整体估算不可用（另有待记账成交或入场余量）'
        )
        text = (
            f"风险预览（未下单）：{row['pair']} {row['direction']}\n"
            f"请求保证金 {row['margin']:g}U，杠杆 {row['leverage']:g}倍\n"
            f"参考入场 {row['reference_price']:g}，预计数量 {row['amount']:g}\n"
            f"名义仓位 {row['notional']:g}U，保护止损 {row['stop_price']:g}，"
            f"距离 {row['stop_distance_pct']:.3f}%\n"
            f"{scope}价格损失 {row['price_loss']:.4f}U＋费用参考 {row['fees']:.4f}U\n"
            f'{loss_text}\n'
            f"助手敞口：持仓 {row['exposure']['position_notional']:g}U＋"
            f"挂单 {row['exposure']['pending_notional']:g}U；"
            f"新增后约 {row['projected_total_notional']:g}U\n"
        )
        if row.get('target_description'):
            text += (
                row['target_description']
                + '\n参考TP价格：'
                + ', '.join(f'{v:g}' for v in row.get('resolved_targets', []))
                + '\n'
            )
        if row.get('tp_preview'):
            text += row['tp_preview'] + '\n'
        limits = row['limits']
        if limits:
            stop_loss_cap = limits['max_stop_loss_usdt']
            loss_limit = '估算亏损上限已关闭' if stop_loss_cap is None else f'估算亏损 {stop_loss_cap:g}U'
            text += (
                f"上限：保证金 {limits['max_margin_usdt']:g}U／杠杆 {limits['max_leverage']:g}倍／"
                f"总敞口 {limits['max_total_notional_usdt']:g}U／"
                f'{loss_limit}\n'
            )
        else:
            text += '额度限制未启用，不能把本预览当作额度保护。\n'
        text += status + ('：' + '；'.join(row['reasons']) if row['reasons'] else '')
        return text + '\n实际提交会重新核对；余额和交易所规则仍适用。估算不含未来滑点、跳价与资金费，不保证最终亏损上限。'

    @authorized_only
    async def _preview(self, update, context):
        await self._preview_args(context.args or [])

    @authorized_only
    async def _preview_history(self, update, context):
        query = update.callback_query
        await query.answer()
        await self._preview_args([query.data.removeprefix('preview_request:')])

    async def _preview_args(self, args):
        try:
            source = None
            if len(args) == 1 and re.fullmatch('[0-9a-f]{24}', args[0]):
                source = args[0]
                row = await asyncio.to_thread(
                    self._rpc._freqtrade.strategy.entry_requests.get, source
                )
                if row is None:
                    raise ValueError('未找到历史请求，请用 /request 重新选择。')
                saved = row['request']
                # Reuse the normal parser; never reconcile, reserve or mutate the old request.
                request = parse_entry(entry_command(saved).split()[1:], saved['direction'])
            elif len(args) >= 4 and args[0] in ('long', 'short'):
                request = parse_entry(args[1:], args[0])
            else:
                raise ValueError(
                    '风险预览（只读，不下单）\n'
                    '/request 选择历史单的风险预览按钮，或 /preview <请求编号> 带入历史参数。\n'
                    '用法：/preview long|short <币种> <保证金USDT> <杠杆> '
                    'sl=<止损>或loss=<USDT>或sl_pct=<百分比> [price=<限价>]\n'
                    '[tp=<TP1,TP2,TP3>或profit=金额列表或tp_pct=幅度列表] [ttl=24h]\n'
                    'long 做多，short 做空；不填price按市价估算。'
                    '限价单默认24h有效，ttl仅用于限价单。\n'
                    'SL可选sl=价格、loss=USDT、sl_pct=币价百分比；TP可选tp=价格列表、profit=USDT列表、tp_pct=百分比列表。\n'
                    '可选收盘软SL：soft_sl=... soft_tf=4h；仍须设置即时硬止损。\n'
                    '可选延伸：extend_trigger=... extend_tp3=... extend_tf=4h（需三档TP）。\n'
                    '示例（价格仅演示格式，请替换）：\n'
                    '/preview long BTC 10 20 sl=90000 price=95000\n'
                    '/preview short ETH 10 20 sl=3200 price=3100\n'
                    '预览不会开仓；实际开仓请使用 /forcelong 或 /forceshort。'
                )
            await self._show_preview(request, source)
        except (ValueError, RPCException) as error:
            await self._send_msg(str(error), parse_mode=None)
        except Exception as error:
            logger.warning('Entry preview unavailable (%s)', type(error).__name__)
            await self._send_msg('风险预览暂不可用，本命令未下单。', parse_mode=None)

    async def _show_preview(self, request, source=None):
        command = entry_command(request)
        draft = '/preview ' + request['direction'] + ' ' + command.split(' ', 1)[1]
        text = f'历史参数来自请求 {source}；按当前持仓和额度重新估算。\n' if source else ''
        text += '复制下面命令，修改金额、杠杆、price、sl、tp、ttl或收盘规则后发送，即可重新预览：\n' + draft
        if 'stop_loss' not in request and not any(k in request for k in ('loss', 'sl_pct')):
            text += '\n未填写SL：有同向持仓时按当前计划估算；新开仓必须补 sl=...。'
        try:
            row = await self._await_command(self._preview_entry, request)
            text += '\n\n' + self._format_risk_preview(row)
            if row.get('candle_rules'):
                text += '\n' + row['candle_rules'] + '\n风险估算仍按硬SL，不按软SL承诺亏损上限。'
            if row['allowed']:
                text += (
                    '\n\n手动开单指令（自行核对后发送）：\n' + command + '\n发送会创建新开仓/加仓请求；同方向已有持仓会申请加仓，实际提交重新检查。'
                )
        except (ValueError, RPCException) as error:
            text += '\n\n预览未通过（未下单）：' + str(error)
        except Exception as error:
            logger.warning('Entry preview unavailable (%s)', type(error).__name__)
            text += '\n\n风险数据暂不可用，保留上面的预览命令供修改重试；未下单。'
        await self._send_request_text(text)

    @staticmethod
    def _preview_buttons(rows):
        return [
            [
                InlineKeyboardButton(
                    f"风险预览 {i} · {row['request']['pair'].split('/')[0][:12]} "
                    + ('多' if row['request']['direction'] == 'long' else '空'),
                    callback_data='preview_request:' + row['ref'],
                )
            ]
            for i, row in enumerate(rows, 1)
        ] or None

    def _entry_request_status(self, ref):
        store = self._rpc._freqtrade.strategy.entry_requests
        row = store.get(ref)
        if row is None:
            raise ValueError('未找到请求；可能尚未进入交易循环或未成功建立记录')
        if row['state'] in ('submitting', 'unknown'):
            orders = (
                Trade.session.query(Order).filter(Order.ft_order_tag.endswith('|req=' + ref)).all()
            )
            orders = [
                o
                for o in orders
                if o.ft_pair == row['request']['pair']
                and o.ft_order_side == ('sell' if row['request']['direction'] == 'short' else 'buy')
            ]
            if orders:
                trade = orders[0].trade
                return store.set_status(
                    ref,
                    'submitted',
                    {
                        'id': orders[0].ft_trade_id,
                        'leverage': trade.leverage if trade else None,
                        'order_ids': [o.order_id for o in orders],
                    },
                )
            return store.set_status(
                ref, 'unknown', {'message': '提交结果尚未确认，该币种暂停新增入场；核实交易所后可显式 resolve，旧请求不会重发。'}
            )
        if row['state'] == 'reserved':
            return store.set_status(ref, 'rejected', {'message': '请求在提交前中断，未自动重放；请核实后发送新指令。'})
        row['pause'] = store.get_pause(ref)
        return row

    def _cancel_entry_request(self, ref):
        controller = self._rpc._freqtrade.strategy.entry_pause
        if not controller:
            raise ValueError('暂停计划控制未启动')
        controller.cancel(ref)
        return self._entry_request_status(ref)

    def _execute_entry_request(self, request, ref):
        store = self._rpc._freqtrade.strategy.entry_requests
        row, fresh = store.reserve(ref, request)
        if not fresh:
            return self._entry_request_status(ref)
        try:
            for other in store.unresolved(request['pair']):
                if self._entry_request_status(other['ref'])['state'] == 'unknown':
                    raise ValueError(f"该币种请求 {other['ref']} 尚待核实，本次未提交；请先 /request 查询")
            # Native eligibility (especially PAUSED) must fail before plan changes.
            self._rpc._force_entry_validations(
                request['pair'], SignalDirection(request['direction'])
            )
            result = self._submit_entry(request, request_ref=ref)
            return store.set_status(ref, 'submitted', result)
        except Exception as exc:
            Trade.rollback()
            state = store.get(ref)['state']
            if state == 'reserved' or isinstance(exc, self._rpc._freqtrade.strategy.risk_error):
                message = str(exc) if isinstance(exc, ValueError) else '提交前检查失败，未下单，请核对运行状态。'
                return store.set_status(ref, 'rejected', {'message': message})
            logger.warning('Entry submission requires reconciliation (%s)', type(exc).__name__)
            store.set_status(ref, 'unknown', {'message': '交易所提交结果待核实，不会自动重下。'})
            return self._entry_request_status(ref)

    def _resolve_entry_request(self, ref):
        row = self._entry_request_status(ref)
        if row['state'] != 'unknown':
            return row
        pair = row['request']['pair']
        trade = Trade.get_trades([Trade.is_open.is_(True), Trade.pair == pair]).first()
        self._rpc._freqtrade.strategy.ensure_entry_position(pair, trade)
        return self._rpc._freqtrade.strategy.entry_requests.set_status(
            ref, 'resolved', {'message': '已按你的指令核对当前仓位和挂单并解除阻塞；旧请求不会重新提交，新入场请发新指令。'}
        )

    @staticmethod
    def _format_entry_request(row, compact=False):
        states = {
            'reserved': '待执行',
            'submitting': '提交待核实',
            'submitted': '已提交',
            'rejected': '未提交/已拒绝',
            'unknown': '结果待核实',
            'resolved': '已核实解除',
        }
        request, result = row['request'], row['result']
        pause = row.get('pause')
        if pause:
            labels = {
                'watching': '原价挂单',
                'paused': '暂停观察',
                'canceling': '撤单核对中',
                'resuming': '恢复提交中',
                'submitting': '首次提交中',
                'unknown': '回执待核实',
                'filled': '已有成交，原持仓管理',
                'done': '计划结束',
            }
            from datetime import timedelta

            deadline = datetime.fromtimestamp(pause['deadline'], timezone(timedelta(hours=8)))
            entry = pause['request']['entry_price']
            recovery = (
                '现价低于原价可不限距离挂回；现价≥原价需在上方¼R内、完整1m收回允许区域，且15m非偏多'
                if pause['request']['direction'] == 'short'
                else '现价高于原价可不限距离挂回；现价≤原价需在下方¼R内、完整1m收回允许区域，且15m非偏空'
            )
            reason = PAUSE_REASONS.get(pause['decision'], '安静及连续观察15分钟；' + recovery)
            diagnostics = []
            error = pause.get('check_error')
            if error:
                diagnostics.append(
                    f"最近检查：{error['stage']} · {error['reason']}（{local_time(error['at'])}）"
                )
            check = pause.get('last_check')
            if check:
                diagnostics.append(
                    f"最近完整采样：{check['quote']:.8g}（{local_time(check['observed_at'])}）"
                )
                for key, label in (('quiet_until', '安静期门槛'), ('continuity_until', '连续观察门槛')):
                    if check.get(key) is not None:
                        diagnostics.append(label + '：' + local_time(check[key]))
            rejection = pause.get('last_rejection')
            if rejection:
                diagnostics.append(f"最近提交前拒绝：{rejection['message']}（{local_time(rejection['at'])}）")
            if pause['phase'] == 'paused' and pause.get('retry_after'):
                diagnostics.append('重试时间门槛：' + local_time(pause['retry_after']) + '；仍须重新通过行情与风控检查')
            details = '\n'.join(diagnostics)
            if details:
                details += '\n'
            return (
                f"计划 {row['ref']}：{labels.get(pause['phase'], pause['phase'])}\n"
                f"{request['pair']} {request['direction']}，原限价 {entry:g}\n"
                f"{reason}\n"
                f"{details}"
                f"原截止时间：{deadline:%Y-%m-%d %H:%M:%S} 北京时间\n"
                f"/request {row['ref']} cancel 取消计划；已成交部分仍由原保护流程管理。"
            )
        if result.get('pause_ref'):
            return f"入场计划 {row['ref']} 暂缓，尚未下单；/request {row['ref']} 查询或追加 cancel 取消。"
        created = datetime.fromtimestamp(row['created'], timezone.utc)
        command = entry_command(request)
        reuse = f'\n参数还原（复制后修改）：\n{command}'
        if 'stop_loss' not in request and not any(k in request for k in ('loss', 'sl_pct')):
            reuse += '\n原请求未填写SL：当时沿用已有计划；新开仓请补 sl=...。'
        if compact:
            return (
                f"{created:%m-%d %H:%M} UTC · {states[row['state']]}\n" f"编号 {row['ref']}" + reuse
            )
        text = f"请求 {row['ref']}：{states[row['state']]}\n{request['pair']} {request['direction']}\n"
        text += f'创建时间：{created:%Y-%m-%d %H:%M:%S} UTC\n'
        if row['state'] == 'submitted':
            text += f"交易 #{result['id']}，关联订单 {', '.join(result['order_ids'])}。\n"
            leverage = result.get('leverage')
            leverage_text = f'{leverage:g}x' if leverage is not None else '未核实'
            text += f"请求保证金 {request['size']:g} USDT，实际杠杆 {leverage_text}。\n"
            if 'entry_deadline' in request:
                deadline = datetime.fromtimestamp(request['entry_deadline'], timezone.utc)
                text += f'沿用原挂单截止时间 {deadline:%Y-%m-%d %H:%M:%S} UTC。\n'
            elif 'ttl_seconds' in request:
                text += f"限价有效期 {request['ttl_seconds'] // 60} 分钟，从订单创建时计算。\n"
            text += '本请求不会重复下单；实际成交/退出以 /order、/status 和 /trades 为准。'
        else:
            text += result.get('message', '请稍后查询。')
        return text + reuse + '\n重新发送是新请求；同方向已有持仓时会申请加仓。'

    @authorized_only
    async def _request(self, update, context):
        args = context.args or []
        if not args or args[0] == 'page':
            try:
                page = 1 if not args else int(args[1]) if len(args) == 2 else 0
                store = self._rpc._freqtrade.strategy.entry_requests
                rows = await asyncio.to_thread(store.recent, page)
                for row in rows:
                    row['pause'] = await asyncio.to_thread(store.get_pause, row['ref'])
                text = f'开单历史 · 第{page}页\n'
                text += '\n\n'.join(
                    f'{i}. ' + self._format_entry_request(row, compact=True)
                    for i, row in enumerate(rows, 1)
                )
                if not rows:
                    text += '这一页暂无开单请求记录。'
                text += (
                    '\n\n/request <请求编号> 查看详情\n'
                    f'/request page {page + 1} 下一页'
                    + (f' · /request page {page - 1} 上一页' if page > 1 else '')
                    + '\n复制命令修改后重新发送，会成为新开仓/加仓请求；先核对当前持仓。'
                )
                await self._send_request_text(text, keyboard=self._preview_buttons(rows))
            except (ValueError, IndexError):
                await self._send_msg('用法：/request 或 /request page <正整数页码>', parse_mode=None)
            except Exception as error:
                logger.warning('Entry history unavailable (%s)', type(error).__name__)
                await self._send_msg('开单历史暂不可用，本命令未下单。', parse_mode=None)
            return
        if len(args) > 2 or (len(args) == 2 and args[1] not in ('resolve', 'cancel')):
            await self._send_msg(
                '用法：/request [请求编号]；核实后解除未知阻塞：/request <编号> resolve', parse_mode=None
            )
            return
        try:
            function = self._entry_request_status
            if len(args) == 2:
                function = (
                    self._resolve_entry_request
                    if args[1] == 'resolve'
                    else self._cancel_entry_request
                )
            row = await self._await_command(function, args[0])
            await self._send_request_text(
                self._format_entry_request(row), keyboard=self._preview_buttons([row])
            )
        except (ValueError, RPCException) as exc:
            await self._send_msg(str(exc), parse_mode=None)
        except Exception as exc:
            logger.warning('Entry request lookup unavailable (%s)', type(exc).__name__)
            await self._send_msg('请求记录暂不可用，请核对 /order、/status 与交易所；本命令未提交新订单。', parse_mode=None)

    async def _send_request_text(self, text, keyboard=None):
        # 1500 Unicode code points fit even when every character uses two UTF-16 units.
        chunks, current = [], ''
        for line in text.splitlines():
            if len(line) > 1500 and line.startswith(('/forcelong ', '/forceshort ', '/preview ')):
                line = '原命令过长，无法提供完整复制块；请核对原消息参数。'
            for part in [line[i : i + 1500] for i in range(0, len(line), 1500)] or ['']:
                if len(current) + len(part) + 1 > 1500:
                    chunks.append(current)
                    current = ''
                current += ('\n' if current else '') + part
        if current:
            chunks.append(current)
        for i, chunk in enumerate(chunks):
            await self._send_msg(
                request_html(chunk),
                parse_mode='HTML',
                keyboard=keyboard if i == len(chunks) - 1 else None,
            )

    def _submit_entry(self, request, request_ref=None):
        pair = request['pair']
        bot = self._rpc._freqtrade
        strategy = bot.strategy
        existing = Trade.get_trades([Trade.is_open.is_(True), Trade.pair == pair]).first()
        if existing:
            if strategy._execution(existing).get('full_exit'):
                raise ValueError('该持仓正在全平兜底处理中，请确认退出完成后再开仓')
            if strategy._execution(existing).get('extension'):
                raise ValueError('该持仓延伸止盈已生效，不允许加仓重置保护阶段')
            if existing.is_short != (request['direction'] == 'short'):
                raise ValueError('同一币种只允许单方向持仓，请先平掉原方向')
            if existing.has_open_orders:
                raise ValueError('该持仓尚有未完成订单，请先等待成交或撤单')
            if request['leverage'] != existing.leverage:
                raise ValueError('加仓必须沿用现有持仓杠杆')
        strategy.ensure_entry_position(pair, existing)
        strategy.ensure_entry_protection(existing)
        old = deepcopy(strategy.manual_open.get(pair))
        try:
            rate = request.get('entry_price') or bot.exchange.get_rate(
                pair, side='entry', is_short=request['direction'] == 'short', refresh=True
            )
        except Exception:
            raise ValueError('无法取得入场参考价格，本次未提交') from None
        plan = plan_for_entry(strategy, request, existing, rate=rate)
        if has_units(plan) and not plan.get('target_basis', {}).get('anchored'):
            plan['target_basis']['request_ref'] = request_ref
        sl = float(plan['stop_loss'])
        if sl <= rate if request['direction'] == 'short' else sl >= rate:
            raise ValueError('止损必须位于当前入场价的亏损方向')
        if not existing and any(
            (p >= rate if request['direction'] == 'short' else p <= rate)
            for p in plan['exit_points']
        ):
            raise ValueError('止盈必须位于入场价的盈利方向')
        strategy.enforce_entry_risk(request, existing, plan, rate)
        # Explicit stake amounts bypass the native automatic-sizing wallet refresh.
        # Refresh before recording submission intent; failure here cannot place an order.
        try:
            bot.wallets.update(require_update=True)
            available = float(bot.wallets.get_available_stake_amount())
            if not isfinite(available) or available < 0:
                raise ValueError('invalid available balance')
        except Exception:
            raise strategy.risk_error('余额刷新失败，本次未提交，请稍后重试') from None
        if request['size'] > available:
            raise strategy.risk_error(
                f"可用保证金不足（刷新后可用 {available:g} USDT，" f"本次需要 {request['size']:g} USDT），本次未提交，不会自动缩量"
            )
        if request_ref:
            # Account queries can take time while a Telegram pause arrives.
            self._rpc._force_entry_validations(pair, SignalDirection(request['direction']))
            if strategy.entry_pause and strategy.entry_pause.prepare(
                {
                    **request,
                    **(
                        {
                            k: deepcopy(plan[k])
                            for k in ('stop_loss', 'exit_points', 'target_basis')
                            if k in plan
                        }
                        if has_units(plan)
                        else {}
                    ),
                },
                request_ref,
            ):
                return {'pause_ref': request_ref}
            strategy.entry_requests.set_status(request_ref, 'submitting', {})
        strategy.set_manual_plan(pair, plan)
        try:
            with strategy.risk_request(request_ref):
                trade = self._rpc._rpc_force_entry(
                    pair,
                    request.get('entry_price'),
                    order_side=SignalDirection(request['direction']),
                    order_type='limit' if request.get('entry_price') is not None else 'market',
                    stake_amount=request['size'],
                    leverage=request['leverage'],
                    enter_tag='manual_'
                    + request['direction']
                    + ('|ttl=' + str(request['ttl_seconds']) if 'entry_price' in request else '')
                    + (
                        '|until=' + str(request['entry_deadline'])
                        if 'entry_deadline' in request
                        else ''
                    )
                    + ('|req=' + request_ref if request_ref else ''),
                )
            if trade is None:
                raise RPCException('未创建订单')
        except (ValueError, RPCException) as exc:
            if request_ref and not isinstance(exc, strategy.risk_error):
                raise
            if old is None:
                strategy.delete_manual_plan(pair)
            else:
                strategy.set_manual_plan(pair, old, reset_rules=False)
            raise
        bound = deepcopy(strategy.manual_open.get(pair) or plan)
        bound['trade_id'] = trade.id
        strategy.set_manual_plan(pair, bound)
        order_ids = [
            o.order_id
            for o in trade.orders
            if request_ref and (o.ft_order_tag or '').endswith('|req=' + request_ref)
        ]
        if request_ref and not order_ids:
            raise RPCException('订单关联尚未确认')
        result = {'id': trade.id, 'leverage': trade.leverage, 'order_ids': order_ids}
        if strategy.entry_pause:
            strategy.entry_pause.submitted(request_ref, result)
        return result

    @authorized_only
    async def _balance(self, update, context):
        from freqtrade.enums import State

        try:
            bot = self._rpc._freqtrade
            refresh = partial(bot.wallets.update, require_update=True)
            if bot.state == State.STOPPED:
                # Stopped bots do not drain the trading-thread command queue.
                await asyncio.to_thread(refresh)
            else:
                await self._await_command(refresh)
        except Exception:
            await self._send_msg('余额刷新失败，请稍后重试；本次不显示缓存余额。', parse_mode=None)
            return
        await UpstreamTelegram._balance.__wrapped__(self, update, context)

    @authorized_only
    async def _manual(self, update, context):
        plans = self._rpc._freqtrade.strategy.manual_open
        if not plans:
            await self._send_msg('当前没有手动交易计划。', parse_mode=None)
        trades = {trade.pair: trade for trade in Trade.get_open_trades()}
        for pair, plan in list(plans.items()):
            state = (
                trades[pair].get_custom_data('assistant_execution', default={}) or {}
                if pair in trades
                else {}
            )
            await self._send_msg(
                f"{pair} {plan.get('direction')}\n"
                f"硬SL：{plan.get('stop_loss')}\n原TP：{plan.get('exit_points', [])}\n"
                + describe_rules(plan, state)
                + '\n'
                + '实际持仓与移动保护价请查看 /overview。',
                parse_mode=None,
            )

    def _update_plan(self, ident, tokens):
        with self._rpc._freqtrade._exit_lock:
            filters = [Trade.is_open.is_(True)]
            filters.append(
                Trade.id == int(ident) if ident.isdigit() else Trade.pair == normalize_pair(ident)
            )
            trade = Trade.get_trades(filters).first()
            if not trade:
                raise ValueError('未找到该持仓')
            direction = 'short' if trade.is_short else 'long'
            if tokens and tokens[0] in ('long', 'short'):
                if tokens[0] != direction:
                    raise ValueError('不能通过修改计划改变持仓方向')
                tokens = tokens[1:]
            if any(t.startswith('price=') for t in tokens):
                raise ValueError('/setmanual 不修改入场价，请使用开仓指令提交新订单')
            request = parse_entry(
                [trade.pair, str(trade.stake_amount), str(trade.leverage)] + tokens, direction
            )
            if has_units(request):
                raise ValueError('金额/幅度参数用于新开仓；已有仓位请用价格修改SL/TP')
            strategy = self._rpc._freqtrade.strategy
            plan = deepcopy(strategy.manual_open.get(trade.pair) or strategy._plan(trade))
            clear_units(plan, stop='stop_loss' in request, tp='exit_points' in request)
            changed_rules = any(
                field in request and request[field] != plan.get(field) for field in RULE_FIELDS
            )
            changed_tp = request.get('exit_points', plan.get('exit_points')) != plan.get(
                'exit_points'
            )
            if trade.has_open_orders and changed_rules:
                raise ValueError('仍有未完成订单，请先撤单或等待成交再修改收盘规则')
            if strategy._execution(trade).get('extension') and (
                changed_tp
                or any(
                    field in request and request[field] != plan.get(field)
                    for field in RULE_GROUPS['extend_trigger']
                )
            ):
                raise ValueError('延伸止盈已生效，不能修改 TP 或延伸条件；仍可修改SL或平仓')
            if trade.has_open_orders and request.get(
                'exit_points', plan.get('exit_points')
            ) != plan.get('exit_points'):
                raise ValueError('仍有未完成订单，请先撤单或等待成交再修改TP；可以单独收紧SL')
            if changed_tp:
                plan.pop('tp_keep_progress_from', None)
            plan.update({k: v for k, v in request.items() if k not in ('pair', 'entry_price')})
            validate_rules(plan)
            if not plan.get('stop_loss'):
                raise ValueError('请提供 sl=<止损价>')
            plan['trade_id'] = trade.id
            if 'stop_loss' in request:
                result = save_stop_edit(self, trade, plan)
                return f'{trade.pair} {result}'
            if strategy.entry_pause:
                strategy.entry_pause.revise_trade(trade.id, plan)
            strategy.set_manual_plan(trade.pair, plan)
            return f'{trade.pair} 计划已更新。'

    @authorized_only
    async def _set_manual(self, update, context):
        args = context.args or []
        if not args:
            await self._panel_list(update)
            return
        if len(args) < 2:
            await self._send_msg(
                '用法：/setmanual <交易ID或币种> sl=<止损> [tp=<TP1,TP2,TP3>]；也可只修改TP。\n'
                '软SL：soft_sl=<价> soft_tf=4h；延伸：extend_trigger=<价> extend_tp3=<价> extend_tf=4h。\n'
                'soft_sl=off 或 extend_trigger=off 关闭尚未触发的规则。',
                parse_mode=None,
            )
            return
        try:
            async with self._manual_order_lock:
                result = await self._await_command(self._update_plan, args[0], args[1:])
            await self._send_msg(
                f'{result}\n/overview 查看当前规则。',
                parse_mode=None,
            )
        except (ValueError, RPCException) as exc:
            await self._send_msg(str(exc), parse_mode=None)

    def _close_position(self, ident, percentage):
        trade = Trade.get_trades([Trade.is_open.is_(True), Trade.id == int(ident)]).first()
        if not trade:
            raise ValueError('未找到该持仓')
        bot = self._rpc._freqtrade
        rate = bot.exchange.get_rate(trade.pair, side='exit', is_short=trade.is_short, refresh=True)
        requested = (
            trade.amount
            if bot.strategy._execution(trade).get('full_exit')
            else trade.amount * percentage / 100
        )
        amount, reason = bot.strategy.exit_decision(trade, rate, requested, manual=True)
        if reason:
            bot.strategy.request_full_exit(trade, reason, blocked=amount is None)
            if amount is None:
                raise ValueError('整仓也暂不满足平仓规则，已保留记录并请求核验止损，请检查交易所')
        if amount >= trade.amount:
            from datetime import datetime, timezone

            bot.strategy.mark_full_exit_attempt(trade, datetime.now(timezone.utc))
            return self._rpc._rpc_force_exit(ident, ordertype='market')
        return self._rpc._rpc_force_exit(ident, ordertype='market', amount=amount)

    @authorized_only
    async def _close(self, update, context):
        try:
            args = context.args or []
            if len(args) not in (1, 2) or not args[0].isdigit():
                raise ValueError('用法：/close <交易ID> [平仓百分比，默认100]')
            percentage = positive(args[1].removesuffix('%'), '平仓比例') if len(args) == 2 else 100
            if percentage > 100:
                raise ValueError('平仓比例不能大于100%')
            result = await self._await_command(self._close_position, args[0], percentage)
            await self._send_msg(result['result'], parse_mode=None)
        except (ValueError, RPCException) as exc:
            await self._send_msg(str(exc), parse_mode=None)

    @authorized_only
    async def _monitor(self, update, context):
        reports = await asyncio.get_running_loop().run_in_executor(
            None, self._rpc._freqtrade.strategy.get_market_reports
        )
        for report in reports:
            await self._send_msg(report, parse_mode=None)

    @authorized_only
    async def _help(self, update, context):
        await self._send_msg(
            '手动交易助手\n\n'
            '/orders 或 /status table：订单列表 → 点详情 → 点 TP/SL/开仓价，回复数字修改。\n'
            '软止损与延伸TP3分步设置；快速全平与撤单需再次确认。\n'
            '底部键盘可直接选择命令；点击 /preview 查看参数说明和示例。\n'
            '/forcelong BTC 100 3 sl=90000 price=95000 tp=98000,100000,105000\n'
            '限价单默认24h有效，可填 ttl=4h 或 ttl=2d（1m至5d）；市价单不填ttl。\n'
            '收盘软SL：soft_sl=<价> soft_tf=4h；sl仍是必填硬止损。\n'
            '延伸TP3：extend_trigger=<价> extend_tp3=<延伸价> extend_tf=4h（需三档TP）。\n'
            'TP2成交后新收盘满足条件，才延伸TP3并把即时保护推进至TP2；原TP3先到仍退出。\n'
            '收盘周期：15m/1h/4h/1d；/setmanual 也支持，soft_sl=off 或 extend_trigger=off 关闭未触发规则。\n'
            '到期撤单依赖机器人在线和网络；检测到部分成交后撤余量，优先保护已成交仓位。\n'
            '加仓前须实时确认交易所止损；未确认时拒绝加仓，平仓照常。\n'
            '新入场前核对同币种普通/条件挂单；只减仓或整仓退出单可保留，不自动撤外部单。\n'
            '同一开单消息重放只返回原请求；主动发送新消息视为新开仓/加仓请求。\n'
            '/preview long|short BTC <保证金> <杠杆> sl=... [price=...] [tp=...] [ttl=24h] 只读预览\n'
            '/overview 汇总助手持仓、挂单TTL、TP及止损核验快照\n'
            '风险上限覆盖保证金、杠杆、助手总敞口，估算止损亏损上限见 /overview。超限拒绝，不自动缩量。\n'
            '/request 历史开单、复制命令与风险预览按钮；/request page 2 翻页\n'
            '/preview <请求编号> 带入历史参数，复制预览命令修改后再算；预览不会下单\n'
            '/request <编号> resolve 核实后解除未知请求阻塞（不重发旧请求）\n'
            '/forceshort BTC 100 3 sl=105000 tp=98000,95000,90000\n'
            '金额为保证金USDT，后接杠杆；不填price则市价，只接受单个入场价。以上数字仅示范格式。\n'
            '同方向已有持仓时，同一命令用于明确加仓，杠杆须与原仓一致。\n\n'
            '/setmanual <ID或币种> sl=... tp=... 修改持仓计划\n'
            '/manual 查看手动计划；/status table 查看实际仓位与移动止损\n'
            '/forceexit <ID或all> 全平；/close <ID> 50 部分平仓\n'
            '/coo <ID> 撤销未成交订单\n'
            '/monitor 查看三币详细报告；每小时自动一条简报，突破/跌破关键位即时提醒\n'
            '/watch 条件监控：按钮选择到价、收盘、触区确认、突破回踩、假突破收回；分步填价、确认创建。\n'
            '列表可查进度、取消、复制新建；设置仅提醒，不会自动开单。\n'
            '极端放量：每10秒检查三币5m累计量≥前24根均量10倍，盘中通知；同向15分钟冷却，仅提醒。\n'
            '/balance /profit /order /trades /performance 查询账户与成交\n'
            '/start /stopentry /stop /reload_config /health /logs 运行控制\n\n'
            'TP1平初始仓位30%，TP2平剩余50%，TP3清仓；两个TP各平50%，一个TP全平。\n'
            '部分止盈实际成交后，保护位依次移到含交易费的成本价、TP1；空头方向相反。\n'
            '关闭指标开仓、到价补仓、自动选方向、回测和AI调用。监控参考点位不触发交易。',
            parse_mode=None,
        )
