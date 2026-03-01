import asyncio
import os
import io
import sys
import time

from aiogram import Bot, Dispatcher, F
from aiogram.types import (
    Message,
    InlineKeyboardMarkup,
    InlineKeyboardButton,
    CallbackQuery
)
from aiogram.filters import Command

from dotenv import load_dotenv
import openai
from docx import Document

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings


# -------------------- INIT --------------------

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
load_dotenv()

telegram_key = os.getenv("TELEGRAM_TOKEN")
deepseek_api_key = os.getenv("DEEPSEEK_API_KEY")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAGS = {
    "history": {
        "title": "🏰 История Выборга",
        "docx": os.path.join(BASE_DIR, "docs", "history.docx"),
        "chroma": os.path.join(BASE_DIR, "chroma", "history"),
        "system_prompt": "Ты исторический ассистент по истории Выборга."
    },
    "poselki": {
        "title": "🏘 Посёлки Выборгского района",
        "docx": os.path.join(BASE_DIR, "docs", "poselki.docx"),
        "chroma": os.path.join(BASE_DIR, "chroma", "poselki"),
        "system_prompt": "Ты ассистент по поселкам Выборгского района."
    },
    "streets": {
        "title": "🛣 Исторические улицы",
        "docx": os.path.join(BASE_DIR, "docs", "streets.docx"),
        "chroma": os.path.join(BASE_DIR, "chroma", "streets"),
        "system_prompt": "Ты эксперт по историческим названиям улиц в Выборге."
    }
}


# -------------------- LOCAL EMBEDDINGS --------------------

print("🔄 Загружаю embedding модель...")

embeddings = HuggingFaceEmbeddings(
    model_name="intfloat/multilingual-e5-base",
    model_kwargs={"device": "cpu"},
    encode_kwargs={
        "normalize_embeddings": True,
        "batch_size": 16
    }
)

print("✅ Embedding модель загружена")


# -------------------- RAG CORE --------------------

class SimpleRag:

    def read_docx(self, file_path: str) -> str:
        print(f"📖 Читаю файл: {file_path}")
        doc = Document(file_path)
        text = ""
        for p in doc.paragraphs:
            if p.text.strip():
                text += p.text.strip() + "\n\n"
        print(f"✅ Прочитано {len(text)} символов")
        return text.strip()

    def split_text(self, text: str) -> list:
        print("✂️ Разбиваю текст на чанки...")
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=100
        )
        chunks = splitter.split_text(text)
        print(f"✅ Получено чанков: {len(chunks)}")
        return chunks

    def save_to_chroma(self, chunks, persist_directory):
        print("🧠 Строю embeddings и создаю Chroma...")

        chunks = ["passage: " + c for c in chunks]

        start = time.time()

        db = Chroma.from_texts(
            chunks,
            embedding=embeddings,
            persist_directory=persist_directory
        )

        db.persist()

        print(f"✅ Chroma создана за {round(time.time() - start, 2)} сек")

        return db


class SimpleRAGSystemWithLLM(SimpleRag):

    def __init__(self, api_key, system_prompt):
        self.client = openai.OpenAI(
            api_key=api_key,
            base_url="https://api.deepseek.com"
        )
        self.system_prompt = system_prompt

    def ask_question(self, db, question: str, top_k: int = 8) -> str:
        print(f"\n🔎 Вопрос: {question}")

        start = time.time()

        docs = db.similarity_search("query: " + question, k=top_k)

        print(f"📚 Найдено документов: {len(docs)}")

        if not docs:
            return "Информации по этому вопросу не найдено."

        context = "\n\n".join(d.page_content for d in docs)

        print(f"⏱ Поиск занял {round(time.time() - start, 2)} сек")

        prompt = f"""
КОНТЕКСТ:
{context}

ВОПРОС: {question}

ИНСТРУКЦИИ:
1. Отвечай ТОЛЬКО по контексту
2. Если ответа нет — скажи, что информации нет

ОТВЕТ:
"""

        print("🤖 Отправляю запрос в LLM...")

        response = self.client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1,
            max_tokens=600
        )

        print("✅ Ответ получен\n")

        return response.choices[0].message.content.strip()


# -------------------- INIT VECTOR DB --------------------

rags = {}
dbs = {}

for key, cfg in RAGS.items():

    os.makedirs(cfg["chroma"], exist_ok=True)
    rag = SimpleRag()

    db_path = os.path.join(cfg["chroma"], "chroma.sqlite3")

    if not os.path.exists(db_path):
        print(f"\n🚀 Создаю новую базу для: {key}")
        text = rag.read_docx(cfg["docx"])
        chunks = rag.split_text(text)
        db = rag.save_to_chroma(chunks, cfg["chroma"])
    else:
        print(f"\n📦 Загружаю существующую базу для: {key}")
        db = Chroma(
            persist_directory=cfg["chroma"],
            embedding_function=embeddings
        )

    rags[key] = SimpleRAGSystemWithLLM(
        api_key=deepseek_api_key,
        system_prompt=cfg["system_prompt"]
    )

    dbs[key] = db


# -------------------- TELEGRAM --------------------

bot = Bot(telegram_key)
dp = Dispatcher()

user_state = {}


def main_menu():
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text=v["title"], callback_data=k)]
            for k, v in RAGS.items()
        ]
    )


def back_button():
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text="⬅️ В главное меню", callback_data="back")]
        ]
    )


@dp.message(Command("start"))
async def start(msg: Message):
    user_state.pop(msg.from_user.id, None)
    await msg.answer(
        "Выберите раздел 👇",
        reply_markup=main_menu()
    )


@dp.callback_query(F.data.in_(RAGS.keys()))
async def choose(cb: CallbackQuery):
    user_state[cb.from_user.id] = cb.data
    await cb.answer()
    await cb.message.answer(
        "Раздел выбран. Задайте вопрос ✍️",
        reply_markup=back_button()
    )


@dp.callback_query(F.data == "back")
async def back(cb: CallbackQuery):
    user_state.pop(cb.from_user.id, None)
    await cb.answer()
    await cb.message.answer(
        "Выберите раздел 👇",
        reply_markup=main_menu()
    )


@dp.message()
async def question(msg: Message):
    key = user_state.get(msg.from_user.id)

    if not key:
        await msg.answer(
            "Сначала выберите раздел 👆",
            reply_markup=main_menu()
        )
        return

    await msg.answer("Думаю 🤔")

    answer = rags[key].ask_question(dbs[key], msg.text)

    await msg.answer(
        answer,
        reply_markup=back_button()
    )


# -------------------- RUN --------------------

async def main():
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())