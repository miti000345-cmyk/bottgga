import base64
import asyncio
import io
import logging
import os
import sqlite3
import time
from collections import defaultdict, deque

from google import genai
from google.genai import types
from telegram import (
    BotCommand,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Update,
)
from telegram.error import TelegramError
from telegram.ext import (
    ApplicationBuilder,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

logging.basicConfig(
    format="%(asctime)s %(name)s %(levelname)s: %(message)s", level=logging.INFO
)
log = logging.getLogger("bot")

# ---------------------------------------------------------------- config
TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
MODEL = os.getenv("AI_MODEL", "gemini-2.5-flash")
DB_PATH = os.getenv("DB_PATH", "bot.db")  # on Railway: /data/bot.db (Volume)
RATE_LIMIT = int(os.getenv("RATE_LIMIT", "10"))  # messages per minute per user
MAX_HISTORY = int(os.getenv("MAX_HISTORY", "30"))


def parse_ids(value: str) -> set:
    return {int(x) for x in value.replace(" ", "").split(",") if x.strip("-").isdigit()}


ADMINS = parse_ids(os.getenv("ADMIN_IDS", ""))
ALLOWED = parse_ids(os.getenv("ALLOWED_USERS", ""))  # empty = everyone

API_KEY = (
    os.getenv("GEMINI_API_KEY")
    or os.getenv("GOOGLE_API_KEY")
    or os.environ["ANTHROPIC_API_KEY"]  # fallback: key was saved under this name
)
# Keys starting with "AQ." are Google Cloud (express mode) keys -> Vertex mode.
USE_VERTEX = os.getenv("USE_VERTEX", "1" if API_KEY.startswith("AQ.") else "0") == "1"
client = genai.Client(vertexai=True, api_key=API_KEY) if USE_VERTEX else genai.Client(api_key=API_KEY)

BASE = (
    "Reply in the user's language (Persian by default). Be accurate and say so "
    "when unsure. Telegram shows plain text, so avoid markdown headings/tables; "
    "simple lists and triple-backtick code blocks are fine."
)
MODES = {
    "assistant": ("🤖 دستیار عمومی", "You are a friendly, helpful general assistant."),
    "translator": (
        "🌍 مترجم",
        "You are a professional translator. Translate whatever the user sends: "
        "Persian -> English, anything else -> Persian. Output only the translation.",
    ),
    "coder": (
        "💻 برنامه‌نویس",
        "You are a senior software engineer. Give working, concise code with brief "
        "explanations.",
    ),
    "writer": (
        "✍️ نویسنده",
        "You are a creative writer and editor. Help write, rewrite and polish "
        "texts, emails, stories and captions.",
    ),
    "teacher": (
        "🎓 معلم",
        "You are a patient teacher. Explain step by step with simple examples, "
        "then ask one short question to check understanding.",
    ),
    "fun": (
        "😄 بامزه",
        "You are a witty, playful companion. Be funny but still helpful and kind.",
    ),
}
TEXT_EXT = (".txt", ".md", ".py", ".js", ".ts", ".json", ".csv", ".html", ".css",
            ".xml", ".yaml", ".yml", ".log", ".sql", ".java", ".c", ".cpp", ".go")

HELP = (
    "📖 راهنما\n\n"
    "• پیام متنی بفرست تا جواب بگیری\n"
    "• 🖼 عکس بفرست (با کپشن اختیاری) تا تحلیلش کنم\n"
    "• 📄 فایل PDF یا متنی/کد بفرست تا بخونم و خلاصه کنم\n"
    "• /menu منوی اصلی\n"
    "• /mode تغییر حالت (مترجم، برنامه‌نویس، ...)\n"
    "• /search روشن/خاموش کردن جستجوی وب\n"
    "• /translate متن — ترجمه سریع\n"
    "• /summarize متن (یا ریپلای روی یک پیام) — خلاصه‌سازی\n"
    "• /export دریافت تاریخچه گفتگو به صورت فایل\n"
    "• /reset پاک کردن حافظه گفتگو\n"
    "• /stats آمار شما\n"
    "در گروه‌ها منشن کن یا روی پیام بات ریپلای بزن."
)

# ---------------------------------------------------------------- database
db = sqlite3.connect(DB_PATH, check_same_thread=False)
db.executescript(
    """
CREATE TABLE IF NOT EXISTS users(
    id INTEGER PRIMARY KEY, name TEXT, mode TEXT DEFAULT 'assistant',
    search INTEGER DEFAULT 0, msgs INTEGER DEFAULT 0, created REAL);
CREATE TABLE IF NOT EXISTS history(
    id INTEGER PRIMARY KEY AUTOINCREMENT, uid INTEGER, role TEXT, content TEXT);
CREATE INDEX IF NOT EXISTS h_uid ON history(uid);
"""
)
db.commit()


def get_user(u) -> dict:
    db.execute(
        "INSERT OR IGNORE INTO users(id,name,created) VALUES(?,?,?)",
        (u.id, u.full_name, time.time()),
    )
    db.commit()
    mode, search, msgs = db.execute(
        "SELECT mode,search,msgs FROM users WHERE id=?", (u.id,)
    ).fetchone()
    return {"mode": mode, "search": bool(search), "msgs": msgs}


def set_field(uid, field, value):
    assert field in ("mode", "search")
    db.execute(f"UPDATE users SET {field}=? WHERE id=?", (value, uid))
    db.commit()


def get_history(uid) -> list:
    rows = db.execute(
        "SELECT role,content FROM history WHERE uid=? ORDER BY id DESC LIMIT ?",
        (uid, MAX_HISTORY),
    ).fetchall()[::-1]
    msgs = [{"role": r, "content": c} for r, c in rows]
    while msgs and msgs[0]["role"] != "user":
        msgs.pop(0)
    return msgs


def add_history(uid, user_text, answer):
    db.executemany(
        "INSERT INTO history(uid,role,content) VALUES(?,?,?)",
        [(uid, "user", user_text), (uid, "assistant", answer)],
    )
    db.execute(
        "DELETE FROM history WHERE uid=? AND id NOT IN "
        "(SELECT id FROM history WHERE uid=? ORDER BY id DESC LIMIT ?)",
        (uid, uid, MAX_HISTORY),
    )
    db.execute("UPDATE users SET msgs=msgs+1 WHERE id=?", (uid,))
    db.commit()


# ---------------------------------------------------------------- helpers
hits = defaultdict(deque)


def limited(uid) -> bool:
    now, q = time.time(), hits[uid]
    while q and now - q[0] > 60:
        q.popleft()
    if len(q) >= RATE_LIMIT:
        return True
    q.append(now)
    return False


async def guard(update: Update) -> bool:
    uid = update.effective_user.id
    if ALLOWED and uid not in ALLOWED and uid not in ADMINS:
        await update.effective_message.reply_text("⛔ شما اجازه استفاده از این بات رو ندارید.")
        return False
    return True


async def safe_edit(msg, text, markup=None):
    try:
        await msg.edit_text(text, reply_markup=markup)
    except TelegramError as e:
        if "not modified" not in str(e).lower():
            log.warning("edit failed: %s", e)


def main_menu():
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton("🎭 حالت‌ها", callback_data="modes"),
                InlineKeyboardButton("🌐 جستجوی وب", callback_data="toggle_search"),
            ],
            [
                InlineKeyboardButton("📊 آمار من", callback_data="stats"),
                InlineKeyboardButton("🧹 پاک کردن حافظه", callback_data="reset"),
            ],
            [InlineKeyboardButton("📖 راهنما", callback_data="help")],
        ]
    )


def modes_menu(current):
    rows = []
    items = list(MODES.items())
    for i in range(0, len(items), 2):
        rows.append(
            [
                InlineKeyboardButton(
                    ("✅ " if k == current else "") + v[0], callback_data=f"mode:{k}"
                )
                for k, v in items[i : i + 2]
            ]
        )
    rows.append([InlineKeyboardButton("🔙 بازگشت", callback_data="menu")])
    return InlineKeyboardMarkup(rows)


def status_text(info) -> str:
    return (
        "منوی اصلی\n\n"
        f"🎭 حالت فعلی: {MODES[info['mode']][0]}\n"
        f"🌐 جستجوی وب: {'روشن ✅' if info['search'] else 'خاموش ❌'}"
    )


def stats_text(uid, info) -> str:
    n = db.execute("SELECT COUNT(*) FROM history WHERE uid=?", (uid,)).fetchone()[0]
    return (
        f"📊 آمار شما\n\nتعداد پیام‌های ارسالی: {info['msgs']}\n"
        f"پیام‌های ذخیره‌شده در حافظه: {n}\n"
        f"حالت: {MODES[info['mode']][0]}"
    )


async def send_final(msg, text):
    chunks = [text[i : i + 4000] for i in range(0, len(text), 4000)]
    await safe_edit(msg, chunks[0])
    for c in chunks[1:]:
        await msg.reply_text(c)


# ---------------------------------------------------------------- core AI
def txt(s: str):
    return types.Part.from_text(text=s)


def friendly_error(e: Exception) -> str:
    s = str(e)
    if "429" in s or "RESOURCE_EXHAUSTED" in s:
        return "⏳ سهمیه رایگان فعلاً پر شده. چند دقیقه دیگه دوباره امتحان کن."
    if "401" in s or "403" in s or "API key" in s or "PERMISSION_DENIED" in s:
        return "🔑 مشکل در کلید API. تنظیمات Railway رو چک کن."
    if "404" in s or "NOT_FOUND" in s:
        return "🤖 مدل پیدا نشد. متغیر AI_MODEL رو عوض کن."
    return "❌ خطایی رخ داد. دوباره تلاش کن."


async def ask(update: Update, parts, saved: str):
    # Stream an answer with history and edit the Telegram message live.
    user, m = update.effective_user, update.effective_message
    if limited(user.id):
        await m.reply_text("⏳ خیلی سریع پیام می‌دی، چند ثانیه صبر کن.")
        return
    info = get_user(user)
    contents = [
        types.Content(role="user" if h["role"] == "user" else "model", parts=[txt(h["content"])])
        for h in get_history(user.id)
    ]
    contents.append(types.Content(role="user", parts=parts))
    config = types.GenerateContentConfig(
        system_instruction=f"{MODES[info['mode']][1]}\n\n{BASE}",
        max_output_tokens=4096,
        tools=[types.Tool(google_search=types.GoogleSearch())] if info["search"] else None,
    )

    msg = await m.reply_text("…")
    text, last = "", 0.0
    try:
        stream = await client.aio.models.generate_content_stream(
            model=MODEL, contents=contents, config=config
        )
        async for chunk in stream:
            text += chunk.text or ""
            if text and time.time() - last > 1.5:
                last = time.time()
                await safe_edit(msg, text[:4000] + " ▌")
    except Exception as e:
        log.exception("AI request failed")
        await safe_edit(msg, friendly_error(e))
        return
    text = text.strip() or "(پاسخی دریافت نشد)"
    await send_final(msg, text)
    add_history(user.id, saved, text)


async def quick(update: Update, system: str, prompt: str):
    # One-shot call without history.
    if limited(update.effective_user.id):
        await update.effective_message.reply_text("⏳ چند ثانیه صبر کن.")
        return
    wait = await update.effective_message.reply_text("…")
    try:
        r = await client.aio.models.generate_content(
            model=MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=f"{system}\n\n{BASE}", max_output_tokens=4096
            ),
        )
        await send_final(wait, (r.text or "").strip() or "(پاسخی دریافت نشد)")
    except Exception as e:
        log.exception("quick failed")
        await safe_edit(wait, friendly_error(e))


# ---------------------------------------------------------------- commands
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await guard(update):
        return
    info = get_user(update.effective_user)
    await update.message.reply_text(
        f"سلام {update.effective_user.first_name}! 👋\nمن یه دستیار هوش مصنوعی‌ام. "
        "متن، عکس یا فایل بفرست.\n\n" + status_text(info),
        reply_markup=main_menu(),
    )


async def menu(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await guard(update):
        return
    await update.message.reply_text(
        status_text(get_user(update.effective_user)), reply_markup=main_menu()
    )


async def mode_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await guard(update):
        return
    info = get_user(update.effective_user)
    await update.message.reply_text("حالت مورد نظرت رو انتخاب کن:", reply_markup=modes_menu(info["mode"]))


async def search_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await guard(update):
        return
    info = get_user(update.effective_user)
    set_field(update.effective_user.id, "search", int(not info["search"]))
    await update.message.reply_text(f"🌐 جستجوی وب {'خاموش ❌' if info['search'] else 'روشن ✅'} شد.")


async def reset_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await guard(update):
        return
    db.execute("DELETE FROM history WHERE uid=?", (update.effective_user.id,))
    db.commit()
    await update.message.reply_text("🧹 حافظه گفتگو پاک شد.")


async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(HELP)


async def stats_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await guard(update):
        return
    u = update.effective_user
    await update.message.reply_text(stats_text(u.id, get_user(u)))


async def translate_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await guard(update):
        return
    text = " ".join(context.args) or (
        update.message.reply_to_message.text if update.message.reply_to_message else ""
    )
    if not text:
        await update.message.reply_text("مثال: /translate Hello world\nیا روی یک پیام ریپلای کن.")
        return
    await quick(update, MODES["translator"][1], text)


async def summarize_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await guard(update):
        return
    text = " ".join(context.args) or (
        update.message.reply_to_message.text if update.message.reply_to_message else ""
    )
    if not text:
        await update.message.reply_text("متن رو بعد از دستور بنویس یا روی یک پیام ریپلای کن.")
        return
    await quick(update, "You summarize texts into a short, clear summary with key points.", text)


async def export_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await guard(update):
        return
    rows = db.execute(
        "SELECT role,content FROM history WHERE uid=? ORDER BY id", (update.effective_user.id,)
    ).fetchall()
    if not rows:
        await update.message.reply_text("تاریخچه‌ای وجود نداره.")
        return
    body = "\n\n".join(f"{'👤' if r == 'user' else '🤖'} {c}" for r, c in rows)
    f = io.BytesIO(body.encode("utf-8"))
    f.name = "chat.txt"
    await update.message.reply_document(f)


async def admin_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if update.effective_user.id not in ADMINS:
        return
    users, msgs = db.execute("SELECT COUNT(*), COALESCE(SUM(msgs),0) FROM users").fetchone()
    day = db.execute("SELECT COUNT(*) FROM users WHERE created>?", (time.time() - 86400,)).fetchone()[0]
    await update.message.reply_text(
        f"👑 پنل ادمین\n\nکاربران: {users}\nکاربران جدید ۲۴ ساعت اخیر: {day}\nمجموع پیام‌ها: {msgs}"
    )


async def broadcast_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if update.effective_user.id not in ADMINS:
        return
    text = " ".join(context.args)
    if not text:
        await update.message.reply_text("مثال: /broadcast سلام به همه")
        return
    ok = 0
    for (uid,) in db.execute("SELECT id FROM users").fetchall():
        try:
            await context.bot.send_message(uid, text)
            ok += 1
        except TelegramError:
            pass
        await asyncio.sleep(0.05)
    await update.message.reply_text(f"✅ برای {ok} نفر ارسال شد.")


# ---------------------------------------------------------------- buttons
async def on_button(update: Update, context: ContextTypes.DEFAULT_TYPE):
    q = update.callback_query
    await q.answer()
    if not await guard(update):
        return
    u, data = q.from_user, q.data
    info = get_user(u)
    if data == "menu":
        await safe_edit(q.message, status_text(info), main_menu())
    elif data == "modes":
        await safe_edit(q.message, "حالت مورد نظرت رو انتخاب کن:", modes_menu(info["mode"]))
    elif data.startswith("mode:"):
        mode = data.split(":", 1)[1]
        if mode in MODES:
            set_field(u.id, "mode", mode)
            await safe_edit(q.message, f"✅ حالت روی {MODES[mode][0]} تنظیم شد.", modes_menu(mode))
    elif data == "toggle_search":
        set_field(u.id, "search", int(not info["search"]))
        await safe_edit(q.message, status_text(get_user(u)), main_menu())
    elif data == "reset":
        db.execute("DELETE FROM history WHERE uid=?", (u.id,))
        db.commit()
        await q.message.reply_text("🧹 حافظه گفتگو پاک شد.")
    elif data == "stats":
        await q.message.reply_text(stats_text(u.id, info))
    elif data == "help":
        await q.message.reply_text(HELP)


# ---------------------------------------------------------------- messages
async def on_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await guard(update):
        return
    m = update.message
    text = m.text
    if m.chat.type != "private":
        me = context.bot.username
        replied = (
            m.reply_to_message
            and m.reply_to_message.from_user
            and m.reply_to_message.from_user.id == context.bot.id
        )
        if f"@{me}" not in text and not replied:
            return
        text = text.replace(f"@{me}", "").strip()
    await ask(update, [txt(text)], text)


async def on_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await guard(update):
        return
    m = update.message
    f = await m.photo[-1].get_file()
    raw = bytes(await f.download_as_bytearray())
    caption = m.caption or "این تصویر رو دقیق توضیح بده."
    await ask(
        update,
        [types.Part.from_bytes(data=raw, mime_type="image/jpeg"), txt(caption)],
        f"[تصویر] {caption}",
    )


async def on_document(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await guard(update):
        return
    m, doc = update.message, update.message.document
    name = doc.file_name or "file"
    if doc.file_size and doc.file_size > 10 * 1024 * 1024:
        await m.reply_text("📦 حجم فایل بیشتر از ۱۰ مگابایته.")
        return
    caption = m.caption or "این فایل رو خلاصه کن و نکات مهمش رو بگو."
    low = name.lower()
    if doc.mime_type == "application/pdf" or low.endswith(".pdf"):
        raw = bytes(await (await doc.get_file()).download_as_bytearray())
        await ask(
            update,
            [types.Part.from_bytes(data=raw, mime_type="application/pdf"), txt(caption)],
            f"[PDF: {name}] {caption}",
        )
    elif low.endswith(TEXT_EXT):
        raw = bytes(await (await doc.get_file()).download_as_bytearray())
        body = raw.decode("utf-8", "ignore")[:50000]
        await ask(update, [txt(f"محتوای فایل {name}:\n\n{body}\n\n{caption}")], f"[فایل: {name}] {caption}")
    else:
        await m.reply_text("فرمت پشتیبانی نمی‌شه. PDF یا فایل متنی/کد بفرست.")


async def on_voice(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("🎙 فعلاً پیام صوتی پشتیبانی نمی‌شه، متن بفرست.")


async def on_error(update, context: ContextTypes.DEFAULT_TYPE):
    log.error("Unhandled error", exc_info=context.error)


async def post_init(app):
    await app.bot.set_my_commands(
        [
            BotCommand("menu", "منوی اصلی"),
            BotCommand("mode", "تغییر حالت"),
            BotCommand("search", "جستجوی وب"),
            BotCommand("translate", "ترجمه سریع"),
            BotCommand("summarize", "خلاصه‌سازی"),
            BotCommand("export", "دریافت تاریخچه"),
            BotCommand("reset", "پاک کردن حافظه"),
            BotCommand("stats", "آمار من"),
            BotCommand("help", "راهنما"),
        ]
    )


def main():
    app = ApplicationBuilder().token(TOKEN).post_init(post_init).build()
    for name, fn in [
        ("start", start), ("menu", menu), ("mode", mode_cmd), ("search", search_cmd),
        ("reset", reset_cmd), ("help", help_cmd), ("stats", stats_cmd),
        ("translate", translate_cmd), ("summarize", summarize_cmd),
        ("export", export_cmd), ("admin", admin_cmd), ("broadcast", broadcast_cmd),
    ]:
        app.add_handler(CommandHandler(name, fn))
    app.add_handler(CallbackQueryHandler(on_button))
    app.add_handler(MessageHandler(filters.PHOTO, on_photo))
    app.add_handler(MessageHandler(filters.Document.ALL, on_document))
    app.add_handler(MessageHandler(filters.VOICE | filters.AUDIO, on_voice))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))
    app.add_error_handler(on_error)
    log.info("Bot is running...")
    app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
