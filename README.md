# DocuMind AI 🧠📄

> **Intelligent, Grounded Document Question-Answering & Assistant Platform**  
> Built with **Django**, **LangChain**, **Chroma Vector Store**, and **Google Gemini AI**.

DocuMind AI allows teams and individuals to upload company handbooks, contracts, policies, and research documents, then ask Gemini 4 Hydrogen questions about them. You can also ask general questions without uploading a file.

---

## ✨ Features

- **Document Indexing & Knowledge Base**:
  - Upload PDF files directly from the web interface (supports up to 10 MB per file).
  - Automatic text extraction using `pypdf` with OCR fallback for scanned pages.
  - Smart text chunking with `RecursiveCharacterTextSplitter` (400 chars, 80 overlap).
  - SHA-256 fingerprinting to prevent redundant indexing of duplicate documents.
  - Sidebar Knowledge Base listing all indexed documents with file size and chunk counts.

- **Gemini 4 Hydrogen with optional document retrieval**:
  - Vector embeddings powered by Google Gemini (`gemini-embedding-001`) stored in ChromaDB.
  - **Adaptive Relevance Filtering**: Prunes chunks with low confidence or dynamic score drops, preventing irrelevant sections from polluting answers.
  - **Source Attribution & Deduplication**: Only the exact sources directly cited by the model are displayed, eliminating duplicate or unreferenced citations.
  - The Google Gen AI SDK sends each question and up to five matching passages to `gemini-4-hydrogen`. It can answer from general knowledge when no passage matches. The prompt asks it to distinguish general guidance from document-specific claims.

- **User Authentication**:
  - User registration, login, and logout powered by Django's secure authentication system.
  - Session claiming: Any conversations created before logging in are automatically linked to your account upon signing in.
  - Displays user profile badge and sign-out controls in the sidebar.

- **Persistent Multi-Session Chat History**:
  - Store and resume multiple conversations across browser sessions.
  - Auto-titles conversation threads based on the first question asked.
  - Reload past conversation messages along with verified source citations.
  - Delete past conversation threads with a single click.

- **Sleek, Responsive UI**:
  - Modern dual-pane interface (dark collapsible sidebar + clean chat stream).
  - Interactive suggestion chips for quick testing.
  - Collapsible document uploader drawer with real-time indexing feedback.
  - Visual citation cards with document name, page number, and source excerpts.

---

## 🏗️ Architecture

```
documind-ai/
├── config/                  # Django project configuration
│   ├── settings.py          # Settings, installed apps, media root
│   ├── urls.py              # Root URL routing
│   └── wsgi.py              # WSGI entry point
├── chatbot/                 # Core AI application
│   ├── models.py            # UploadedDocument, ChatSession, ChatMessage
│   ├── views.py             # Auth, Chat history, Upload, and Ask APIs
│   ├── rag_pipeline.py      # Grounded generation with Gemini & source attribution
│   ├── vector_store.py      # Chroma vector DB, embeddings & adaptive search
│   ├── document_processor.py# PDF text extraction & chunking with OCR fallback
│   ├── admin.py             # Django admin model registration
│   ├── templates/chatbot/   # Single-page responsive application UI
│   │   └── index.html
│   └── migrations/          # Database migrations
├── media/documents/         # Stored PDF uploads
├── chroma_db/               # Persistent Chroma vector store
├── .env                     # API keys and environment variables
├── requirements.txt         # Python package dependencies
└── manage.py                # Django CLI management script
```

---

## 🚀 Getting Started

### 1. Prerequisites
- **Python**: 3.11, 3.12, or 3.13
- **Google Gemini API Key**: Obtain a key from [Google AI Studio](https://aistudio.google.com/).

### 2. Clone and Setup Environment

```powershell
# Navigate to project directory
cd documind-ai

# Create virtual environment
python -m venv .venv

# Activate virtual environment
# On Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# On macOS / Linux:
source .venv/bin/activate
```

### 3. Install Dependencies

```powershell
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root directory (if not already present):

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

### 5. Apply Database Migrations

```powershell
python manage.py makemigrations
python manage.py migrate
```

### 6. (Optional) Create Superuser for Admin Panel

```powershell
python manage.py createsuperuser
```

### 7. Run the Development Server

```powershell
python manage.py runserver
```

Open your browser and navigate to:
```
http://127.0.0.1:8000/
```

---

## Deploy on Render

Use a **Python 3 Web Service** with the repository root as the working directory.
Render can read [render.yaml](render.yaml) through a Blueprint. For an existing
manually configured service, set these values in the dashboard before redeploying.

| Setting | Value |
| --- | --- |
| Build command | `bash build.sh` |
| Start command | `bash start.sh` |
| Health check path | `/health/` |
| Python version | Remove any old `PYTHON_VERSION` override to use `.python-version` (3.13). |
| `GEMINI_API_KEY` | Set the key in Environment. It needs access to the embedding and chat models. |
| `DJANGO_SECRET_KEY` | Keep a stable random secret. A new Blueprint generates one. |

For a manually configured service without a Django secret, run
`.\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(64))"`
in PowerShell and paste the output into Render's Environment settings. Keep both
secrets out of Git. Render provides the port and public hostname automatically.

**Storage:** Use one instance. For durable storage, attach a
[Render persistent disk](https://render.com/docs/disks) at `/var/data` and set
`DOCUMIND_DATA_DIR=/var/data` before the first deployment. The mount must exist
at runtime. Migrations run on startup and create the SQLite database there.
Uploads and the Chroma index use the same directory. Without a disk, accounts,
chat history, uploads and the index can disappear on restart, redeploy or free
service spin-down. A fresh deployment starts empty. Local data is excluded from Git.

**Verification:** Visit `/health/` and expect HTTP 200. Register a test account,
upload `sample_handbook.pdf`, ask about annual leave and check the source citation.
Health checks skip Gemini. Use only public test documents on a shared deployment
because the current retriever searches a shared document collection.

Run `python manage.py test chatbot` locally to test the upload and retrieval flow
with simulated Gemini responses.

## 📖 How to Use

1. **Upload a PDF**:
   - Click the **"Upload Document"** button in the top right header.
   - Choose any PDF document (e.g. employee handbook, policy, contract).
   - Click **"Index PDF"**. You will receive confirmation showing the number of text chunks created.
2. **Ask Questions**:
   - Type your question in the bottom input bar (e.g., *"What is the annual leave policy?"*).
   - Press **Enter** or click **Ask**.
3. **Inspect Citations**:
   - Verified answers display expandable **"Relevant Sources"** cards showing the exact document name, page number, and source passage excerpt.
4. **Sign In & Save History**:
   - Click **"Sign In / Register"** in the lower sidebar.
   - Register a new account or sign in to save chat conversations to your profile. Storage lifetime depends on the deployment.
5. **Manage Conversations**:
   - Click **"+ New Conversation"** to start a fresh thread.
   - Click any conversation title in the sidebar to review past discussions.
   - Hover over a conversation and click `×` to delete it.

---

## 🛠️ API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Main single-page application UI |
| `POST` | `/ask/` | Generate an answer with optional PDF citations |
| `POST` | `/upload/` | Upload and index a new PDF document |
| `GET` | `/api/user/` | Check current user authentication status |
| `POST` | `/api/register/` | Register a new user account |
| `POST` | `/api/login/` | Log in with username and password |
| `POST` | `/api/logout/` | Log out current session |
| `GET` | `/api/chats/` | List all conversation sessions for user |
| `POST` | `/api/chats/new/` | Create a new conversation session |
| `GET` | `/api/chats/<id>/` | Fetch all messages and citations for a session |
| `DELETE` | `/api/chats/<id>/` | Delete a conversation session |
| `GET` | `/api/documents/` | List all indexed documents in knowledge base |

---

## 🔒 Security & Best Practices

- **CSRF Protection**: All `POST` / `DELETE` requests require the standard Django `X-CSRFToken` header.
- **Check citations**. The server builds source cards from retrieved passages. Review the original PDF before relying on model-generated claims.
- **Safe Uploads**: Uploaded files are renamed using unique UUID prefixes to prevent filename collision or path traversal vulnerabilities.
- **Size Limits**: PDF uploads are capped at 10 MB per document.

---

## 📄 License
This project is licensed under the MIT License.


App Url:https://documind-ai-rag-n51r.onrender.com/
