import chromadb
from chromadb.utils import embedding_functions

class BrowserMemoryStore:
    def __init__(self):
        self.client = chromadb.PersistentClient(path="./browser_memory_db")
        self.ef = embedding_functions.DefaultEmbeddingFunction()
        self.collection = self.client.get_or_create_collection(
            name="browser_memories",
            embedding_function=self.ef,
            metadata={"hnsw:space": "cosine"}
        )

    def add_memory(self, memory_id: str, content: str, metadata: dict = None):
        try:
            self.collection.add(
                documents=[content],
                ids=[memory_id],
                metadatas=[metadata or {}]
            )
        except Exception:
            pass  # Already exists

    def retrieve_relevant(self, query: str, n_results: int = 3):
        results = self.collection.query(
            query_texts=[query],
            n_results=min(n_results, self.collection.count())
        )
        memories = []
        if results["documents"] and results["documents"][0]:
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0]
            ):
                memories.append({
                    "content": doc,
                    "metadata": meta,
                    "relevance": round((1 - dist) * 100, 1)
                })
        return memories

    def seed_memories(self):
        """Seed with realistic browsing history memories."""
        memories = [
            ("mem_1",  "User is building a SaaS payment feature using Stripe API with TypeScript and React",                         {"category": "project",    "url": "stripe.com/docs"}),
            ("mem_2",  "User prefers TypeScript over JavaScript for all frontend work",                                               {"category": "preference", "url": ""}),
            ("mem_3",  "User had a bug with Stripe webhooks — signature verification failing due to raw body parsing issue",          {"category": "bug",        "url": "stripe.com/docs/webhooks"}),
            ("mem_4",  "User working on Jira ticket DEV-342: implement subscription billing with monthly and annual plans",           {"category": "task",       "url": "jira.company.com"}),
            ("mem_5",  "User researched React hooks — useEffect and useState patterns for async data fetching",                       {"category": "research",   "url": "react.dev"}),
            ("mem_6",  "User tech stack: Next.js, TypeScript, PostgreSQL, Prisma ORM, Stripe, deployed on Vercel",                   {"category": "context",    "url": ""}),
            ("mem_7",  "User reading about LangChain agents and tool calling for an AI side project",                                 {"category": "research",   "url": "python.langchain.com"}),
            ("mem_8",  "User debugging CORS issue in FastAPI backend when called from React frontend",                                {"category": "bug",        "url": "fastapi.tiangolo.com"}),
            ("mem_9",  "User researching PostgreSQL query optimization — indexing strategies for large tables with millions of rows", {"category": "research",   "url": "postgresql.org/docs"}),
            ("mem_10", "User prefers Tailwind CSS for styling, avoids CSS modules and styled-components",                             {"category": "preference", "url": ""}),
            ("mem_11", "User implementing authentication with NextAuth.js using Google OAuth and JWT sessions",                       {"category": "project",    "url": "next-auth.js.org"}),
            ("mem_12", "User researching Docker containerization for deploying Next.js app with multi-stage builds",                  {"category": "research",   "url": "docs.docker.com"}),
            ("mem_13", "User reading about RAG pipelines and ChromaDB vector databases for an AI data project",                      {"category": "research",   "url": "docs.trychroma.com"}),
            ("mem_14", "User team uses GitHub for version control and Linear for sprint and project management",                      {"category": "context",    "url": ""}),
            ("mem_15", "User researching SaaS pricing strategies — comparing monthly vs annual subscription models",                  {"category": "research",   "url": "stripe.com/atlas"}),
        ]
        for mem_id, content, metadata in memories:
            self.add_memory(mem_id, content, metadata)
        print(f"✅ Seeded {len(memories)} memories into ChromaDB")

    def count(self):
        return self.collection.count()
