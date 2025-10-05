import os
import json
import asyncio
from fastapi import FastAPI, Request, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from pydantic_core import core_schema
from dotenv import load_dotenv
import datetime
from motor.motor_asyncio import AsyncIOMotorClient
from bson import ObjectId
from typing import List, Optional
from llama_cpp import Llama
import uvicorn

# --- Configuration & Setup ---
load_dotenv()
app = FastAPI()

# --- CORS Middleware ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Model Loading ---
MODEL_PATH = "./Meta-Llama-3-8B-Instruct.Q5_K_M.gguf"
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"MODEL NOT FOUND: Please download 'llama-3-8b-instruct.q5_k_m.gguf' and place it at {MODEL_PATH}")

print("🧠 Loading local Custom LLM model...")
llm = Llama(
    model_path=MODEL_PATH,
    chat_format="llama-3",
    n_ctx=8192,
    n_threads=4,
    n_gpu_layers=0 
)
print("✅ Model loaded successfully!")

# --- Database Connection ---
MONGO_URI = os.getenv('MONGO_URI', 'mongodb://localhost:27017')
client = None
db = None
conversations_collection = None
messages_collection = None
database_available = False

try:
    client = AsyncIOMotorClient(MONGO_URI)
    db = client.chatbot_db
    conversations_collection = db.conversations
    messages_collection = db.messages
    database_available = True
    print("✅ MongoDB client initialized (connection will be tested on first use)")
except Exception as e:
    print(f"⚠️ MongoDB client initialization failed: {e}")
    print("📝 Running in memory-only mode (conversations won't be saved)")
    database_available = False

# --- Pydantic Models & ObjectId Handling ---
# This is the Pydantic v2 compliant way to handle MongoDB's ObjectId
class PyObjectId(ObjectId):
    @classmethod
    def __get_pydantic_core_schema__(cls, _source_type, _handler):
        return core_schema.json_or_python_schema(
            json_schema=core_schema.str_schema(),
            python_schema=core_schema.is_instance_schema(ObjectId),
            serialization=core_schema.plain_serializer_function_ser_schema(
                lambda x: str(x)
            ),
        )

class Conversation(BaseModel):
    id: PyObjectId = Field(default_factory=PyObjectId, alias="_id")
    title: str
    created_at: datetime.datetime

    class Config:
        populate_by_name = True
        arbitrary_types_allowed = True
        json_encoders = {ObjectId: str}
    
    @classmethod
    def from_mongo(cls, data):
        """Convert MongoDB document to Conversation model, handling field name variations"""
        if 'timestamp' in data and 'created_at' not in data:
            data['created_at'] = data['timestamp']
        return cls(**data)

class Message(BaseModel):
    id: PyObjectId = Field(default_factory=PyObjectId, alias="_id")
    conversation_id: PyObjectId
    user_message: str
    bot_message: str
    timestamp: datetime.datetime

    class Config:
        populate_by_name = True
        arbitrary_types_allowed = True
        json_encoders = {ObjectId: str}

class ChatMessage(BaseModel):
    message: str
    conversation_id: Optional[str] = None


# --- Global State & System Prompts ---
cancel_generation = False
SYSTEM_PROMPT = """You are a helpful AI assistant created by Karan Singh Rathore."""
TITLE_PROMPT_TEMPLATE = """
Based on the following conversation, create a short, descriptive title of 5 words or less.
Do not use quotes or special characters.

User: "{user_message}"
Assistant: "{bot_message}"

Title:
"""

# --- Database Connection Helper ---
import time
_last_connection_test = 0
_connection_test_interval = 30  # Test connection every 30 seconds
_connection_cache_duration = 60  # Cache connection status for 60 seconds

async def test_database_connection():
    """Test if the database connection is working with caching"""
    global database_available, _last_connection_test
    
    current_time = time.time()
    
    # If we tested recently and it failed, don't test again for a while
    if not database_available and (current_time - _last_connection_test) < _connection_cache_duration:
        return False
    
    # If we tested recently and it succeeded, don't test again for a while
    if database_available and (current_time - _last_connection_test) < _connection_test_interval:
        return True
    
    if not client:
        database_available = False
        _last_connection_test = current_time
        return False
    
    try:
        await client.admin.command('ping')
        database_available = True
        _last_connection_test = current_time
        return True
    except Exception as e:
        # Only print error message if we haven't tested recently
        if (current_time - _last_connection_test) > _connection_cache_duration:
            print(f"❌ Database connection test failed: {e}")
        database_available = False
        _last_connection_test = current_time
        return False

# --- API Endpoints ---
@app.get("/", response_class=FileResponse)
async def get_chat_page():
    if os.path.exists("templates/index.html"):
        return FileResponse("templates/index.html")
    raise HTTPException(status_code=404, detail="index.html not found in templates folder")

@app.get("/conversations", response_model=List[Conversation])
async def get_conversations():
    if not await test_database_connection():
        return []
    try:
        # Sort by created_at, but fallback to timestamp if created_at doesn't exist
        convos = await conversations_collection.find().sort([("created_at", -1), ("timestamp", -1)]).to_list(length=100)
        # Handle both 'created_at' and 'timestamp' field names
        return [Conversation.from_mongo(convo) for convo in convos]
    except Exception as e:
        print(f"❌ Error fetching conversations: {e}")
        return []

@app.get("/conversations/{conversation_id}", response_model=List[Message])
async def get_conversation_messages(conversation_id: str):
    if not await test_database_connection():
        return []
    try:
        messages = await messages_collection.find({"conversation_id": ObjectId(conversation_id)}).sort("timestamp", 1).to_list(length=1000)
        return messages
    except Exception as e:
        print(f"❌ Error fetching conversation messages: {e}")
        return []

@app.get("/health")
async def health_check():
    """Health check endpoint to test database connection"""
    db_connected = await test_database_connection()
    
    if not db_connected:
        return {
            "status": "healthy",
            "database": "disconnected",
            "conversations_count": 0,
            "messages_count": 0,
            "mongo_uri_configured": bool(MONGO_URI),
            "mode": "memory_only"
        }
    
    try:
        conversations_count = await conversations_collection.count_documents({})
        messages_count = await messages_collection.count_documents({})
        
        return {
            "status": "healthy",
            "database": "connected",
            "conversations_count": conversations_count,
            "messages_count": messages_count,
            "mongo_uri_configured": bool(MONGO_URI),
            "mode": "database"
        }
    except Exception as e:
        return {
            "status": "unhealthy",
            "database": "disconnected",
            "error": str(e),
            "mongo_uri_configured": bool(MONGO_URI),
            "mode": "error"
        }

@app.post("/migrate-database")
async def migrate_database():
    """Migrate database to standardize field names"""
    if not await test_database_connection():
        return {
            "status": "error",
            "error": "Database not available"
        }
    
    try:
        # Find conversations with 'timestamp' field and rename to 'created_at'
        result = await conversations_collection.update_many(
            {"timestamp": {"$exists": True}, "created_at": {"$exists": False}},
            {"$rename": {"timestamp": "created_at"}}
        )
        
        return {
            "status": "success",
            "migrated_conversations": result.modified_count,
            "message": f"Migrated {result.modified_count} conversations from 'timestamp' to 'created_at'"
        }
    except Exception as e:
        return {
            "status": "error",
            "error": str(e)
        }

@app.post("/test-database")
async def test_database_endpoint():
    """Manually test database connection and reset cache"""
    global _last_connection_test
    _last_connection_test = 0  # Reset cache to force immediate test
    
    db_connected = await test_database_connection()
    
    if db_connected:
        try:
            conversations_count = await conversations_collection.count_documents({})
            messages_count = await messages_collection.count_documents({})
            return {
                "status": "success",
                "database": "connected",
                "conversations_count": conversations_count,
                "messages_count": messages_count,
                "message": "Database connection successful"
            }
        except Exception as e:
            return {
                "status": "error",
                "database": "connected_but_error",
                "error": str(e)
            }
    else:
        return {
            "status": "error",
            "database": "disconnected",
            "message": "Database connection failed"
        }

async def generate_title(user_message, bot_message):
    prompt = TITLE_PROMPT_TEMPLATE.format(user_message=user_message, bot_message=bot_message)
    response = llm(prompt, max_tokens=15, stop=["\n"], echo=False)
    title = response['choices'][0]['text'].strip()
    return title if title else "New Conversation"

async def stream_chat_responses(request: Request, user_message: str, conversation_id: Optional[str]):
    global cancel_generation
    
    conversation_history_for_api = []
    db_connected = await test_database_connection()
    
    if conversation_id and db_connected:
        try:
            # Fetch last 5 turns (10 messages) for context
            history_cursor = messages_collection.find({"conversation_id": ObjectId(conversation_id)}).sort("timestamp", -1).limit(5)
            history = await history_cursor.to_list(length=5)
            for turn in reversed(history):
                conversation_history_for_api.append({"role": "user", "content": turn['user_message']})
                conversation_history_for_api.append({"role": "assistant", "content": turn['bot_message']})
        except Exception as e:
            print(f"❌ Error fetching conversation history: {e}")
            conversation_history_for_api = []

    messages_for_api = [{"role": "system", "content": SYSTEM_PROMPT}] + conversation_history_for_api + [{"role": "user", "content": user_message}]
    
    completion_chunks = llm.create_chat_completion(
        messages=messages_for_api,
        max_tokens=4096,
        temperature=0.7,
        stream=True
    )
    
    full_response = ""
    try:
        if not conversation_id and db_connected:
            try:
                new_convo_doc = {"title": "New Chat", "created_at": datetime.datetime.now(datetime.timezone.utc)}
                result = await conversations_collection.insert_one(new_convo_doc)
                conversation_id = str(result.inserted_id)
                print(f"✅ New conversation created with ID: {conversation_id}")
                yield f"data: {json.dumps({'conversation_id': conversation_id})}\n\n"
            except Exception as convo_error:
                print(f"❌ Error creating conversation: {convo_error}")
                # Continue without conversation_id - messages won't be saved
        elif not db_connected:
            # Generate a temporary conversation ID for memory-only mode
            conversation_id = f"temp_{datetime.datetime.now().timestamp()}"
            yield f"data: {json.dumps({'conversation_id': conversation_id})}\n\n"

        for chunk in completion_chunks:
            if await request.is_disconnected() or cancel_generation:
                print("🚫 Generation cancelled.")
                cancel_generation = False
                break

            delta = chunk['choices'][0]['delta']
            content = delta.get("content", "")
            if content:
                full_response += content
                yield f"data: {json.dumps({'token': content})}\n\n"
        
    except asyncio.CancelledError:
        print("🚫 Generation cancelled due to client disconnect.")
    
    finally:
        if full_response and db_connected:
            try:
                # Save the message to database
                message_doc = {
                    "conversation_id": ObjectId(conversation_id),
                    "user_message": user_message,
                    "bot_message": full_response,
                    "timestamp": datetime.datetime.now(datetime.timezone.utc)
                }
                result = await messages_collection.insert_one(message_doc)
                print(f"✅ Message saved with ID: {result.inserted_id}")
                
                # If it was the first message, generate and update the title
                if not conversation_history_for_api:
                    try:
                        title = await generate_title(user_message, full_response)
                        update_result = await conversations_collection.update_one(
                            {"_id": ObjectId(conversation_id)}, 
                            {"$set": {"title": title}}
                        )
                        if update_result.modified_count > 0:
                            print(f"✅ New conversation '{title}' saved.")
                        else:
                            print(f"⚠️ Failed to update conversation title for {conversation_id}")
                    except Exception as title_error:
                        print(f"❌ Error generating/updating title: {title_error}")
                else:
                    print(f"✅ Message saved to conversation {conversation_id}.")
            except Exception as db_error:
                print(f"❌ Database error: {db_error}")
                print(f"❌ Failed to save message for conversation {conversation_id}")
        elif full_response and not db_connected:
            print("📝 Message generated in memory-only mode (not saved to database)")
        else:
            print("⚠️ No response to save (empty or cancelled)")


@app.post("/chat")
async def chat_endpoint(request: Request, chat_message: ChatMessage):
    global cancel_generation
    cancel_generation = False
    return StreamingResponse(stream_chat_responses(request, chat_message.message, chat_message.conversation_id), media_type="text/event-stream")

@app.post("/cancel_generation")
async def cancel_generation_endpoint():
    global cancel_generation
    print("🛑 Received stop signal.")
    cancel_generation = True
    return {"status": "cancellation requested"}

@app.delete("/conversations/{conversation_id}")
async def delete_conversation(conversation_id: str):
    if not await test_database_connection():
        raise HTTPException(status_code=503, detail="Database not available")
    
    try:
        # Validate conversation_id
        if not conversation_id or conversation_id == "undefined" or conversation_id == "null":
            raise HTTPException(status_code=400, detail="Invalid conversation ID")
        
        # Validate ObjectId format
        try:
            convo_id = ObjectId(conversation_id)
        except Exception as oid_error:
            print(f"Invalid ObjectId format: {conversation_id} - {oid_error}")
            raise HTTPException(status_code=400, detail="Invalid conversation ID format")
        
        # Delete conversation and associated messages
        convo_result = await conversations_collection.delete_one({"_id": convo_id})
        messages_result = await messages_collection.delete_many({"conversation_id": convo_id})
        
        if convo_result.deleted_count == 0:
            raise HTTPException(status_code=404, detail="Conversation not found")
        
        print(f"🗑️ Deleted conversation {conversation_id} and {messages_result.deleted_count} messages")
        return {"status": "success", "deleted_messages": messages_result.deleted_count}
    except HTTPException:
        raise
    except Exception as e:
        print(f"Error deleting conversation: {e}")
        raise HTTPException(status_code=500, detail="Failed to delete conversation")

if os.path.exists("static"):
    app.mount("/static", StaticFiles(directory="static"), name="static")

if __name__ == "__main__":
    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=True)

