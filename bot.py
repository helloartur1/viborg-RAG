import asyncio
import os
import io
import sys

from aiogram import Bot, Dispatcher, F
from aiogram.types import (
    Message,
    InlineKeyboardMarkup,
    InlineKeyboardButton,
    CallbackQuery
)
from aiogram.filters import Command

import openai
from docx import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

# -------------------- UTF-8 --------------------
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# -------------------- TOKENS --------------------
telegram_key = os.getenv("TELEGRAM_TOKEN")
api_key = os.getenv("OPENAI_API_KEY")
deepseek_api_key = os.getenv("DEEPSEEK_API_KEY")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# -------------------- RAG CONFIG --------------------
RAGS = {
    "history": {
        "title": "history",
        "docx": os.path.join(BASE_DIR, "docs", "history.docx"),  
        "chroma": os.path.join(BASE_DIR, "chroma", "history"),   
        "system_prompt": "Ты исторический ассистент по истории Выборга."
    },
    "poselki": {
        "title": "Поселки",
        "docx": os.path.join(BASE_DIR, "docs", "poselki.docx"),  
        "chroma": os.path.join(BASE_DIR, "chroma", "poselki"),   
        "system_prompt": "Ты исторический ассистент по улицам г. Выборга."
    },
    "streets": {
        "title": "streets",
        "docx": os.path.join(BASE_DIR, "docs", "streets.docx"), 
        "chroma": os.path.join(BASE_DIR, "chroma", "streets"),  
        "system_prompt": "Ты эксперт по историческим названиям улиц в Выборге."
    }
}

class SimpleRag:
    def read_docx(self, file_path: str) -> str:
        doc = Document(file_path)
        text = ""
        for p in doc.paragraphs:
            if p.text.strip():
                text += p.text.strip() + "\n\n"
        return text.strip()

    def split_text(self, text: str) -> list:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1200,
            chunk_overlap=0,
            separators=["\n\n"]
        )
        return splitter.split_text(text)

    def save_to_chroma(self, chunks, embeddings, persist_directory):
        db_path = os.path.join(persist_directory, "chroma.sqlite3")
        if os.path.exists(db_path):
            return Chroma(
                persist_directory=persist_directory,
                embedding_function=embeddings
            )
        db = Chroma.from_texts(chunks, embeddings, persist_directory=persist_directory)
        db.persist()
        return db


class SimpleRAGSystemWithLLM(SimpleRag):
    def __init__(self, api_key, system_prompt):
        self.client = openai.OpenAI(
            api_key=api_key,
            base_url="https://api.deepseek.com"
        )
        self.system_prompt = system_prompt

    def ask_question(self, db, question: str, top_k: int = 15) -> str:
        docs = db.similarity_search(question, k=top_k)
        context = "\n\n".join(d.page_content for d in docs)

        prompt = f"""
КОНТЕКСТ:
{context}

ВОПРОС: {question}

ИНСТРУКЦИИ:
1. Отвечай ТОЛЬКО по контексту
2. Если ответа нет — скажи, что информации нет

ОТВЕТ:
"""

        response = self.client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1,
            max_tokens=700
        )
        return response.choices[0].message.content.strip()


embeddings = OpenAIEmbeddings(
    model="text-embedding-3-large",
    api_key=OPENAI_API_KEY
)

rags = {}
dbs = {}

for key, cfg in RAGS.items():
    os.makedirs(cfg["chroma"], exist_ok=True)
    rag = SimpleRag()

    db_path = os.path.join(cfg["chroma"], "chroma.sqlite3")
    if not os.path.exists(db_path):
        text = rag.read_docx(cfg["docx"])
        chunks = rag.split_text(text)
        db = rag.save_to_chroma(chunks, embeddings, cfg["chroma"])
    else:
        db = Chroma(
            persist_directory=cfg["chroma"],
            embedding_function=embeddings
        )

    rags[key] = SimpleRAGSystemWithLLM(
        api_key=DEEPSEEK_API_KEY,
        system_prompt=cfg["system_prompt"]
    )
    dbs[key] = db


# -------------------- TELEGRAM BOT --------------------
bot = Bot(TELEGRAM_TOKEN)
dp = Dispatcher()

user_state = {}  # user_id -> rag key


def keyboard():
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text=v["title"], callback_data=k)]
            for k, v in RAGS.items()
        ]
    )


@dp.message(Command("start"))
async def start(msg: Message):
    print('fsfsdfsd')
    await msg.answer(
        "Выберите раздел по истории Выборга 👇",
        reply_markup=keyboard()
    )


@dp.callback_query(F.data.in_(RAGS.keys()))
async def choose(cb: CallbackQuery):
    user_state[cb.from_user.id] = cb.data
    await cb.answer()
    await cb.message.answer("Раздел выбран. Задайте вопрос ✍️")


@dp.message()
async def question(msg: Message):
    key = user_state.get(msg.from_user.id)
    if not key:
        await msg.answer("Сначала выберите раздел 👆")
        return

    await msg.answer("Думаю 🤔")
    answer = rags[key].ask_question(dbs[key], msg.text)
    await msg.answer(answer)


# -------------------- RUN --------------------
async def main():
    await dp.start_polling(bot)

if __name__ == "__main__":
    asyncio.run(main())
