#!/usr/bin/env python3
"""
Database Connection Fixer for Karan's AI Chatbot

This script helps you fix MongoDB connection issues by:
1. Testing your current connection
2. Providing suggestions for fixing common issues
3. Offering to switch to memory-only mode
"""

import os
import asyncio
from motor.motor_asyncio import AsyncIOMotorClient
from dotenv import load_dotenv

def print_header():
    print("=" * 60)
    print("🔧 Karan's AI Chatbot - Database Connection Fixer")
    print("=" * 60)

def print_section(title):
    print(f"\n📋 {title}")
    print("-" * 40)

async def test_connection(uri):
    """Test MongoDB connection"""
    try:
        client = AsyncIOMotorClient(uri)
        await client.admin.command('ping')
        await client.close()
        return True, "Connection successful!"
    except Exception as e:
        return False, str(e)

def get_current_config():
    """Get current database configuration"""
    load_dotenv()
    mongo_uri = os.getenv('MONGO_URI', 'mongodb://localhost:27017')
    
    print_section("Current Configuration")
    print(f"MONGO_URI: {mongo_uri}")
    
    if mongo_uri == 'mongodb://localhost:27017':
        print("📍 Using default local MongoDB")
    elif 'mongodb+srv://' in mongo_uri:
        print("☁️  Using MongoDB Atlas (cloud)")
    else:
        print("🔗 Using custom MongoDB connection")
    
    return mongo_uri

async def main():
    print_header()
    
    # Get current configuration
    current_uri = get_current_config()
    
    # Test current connection
    print_section("Testing Current Connection")
    success, error = await test_connection(current_uri)
    
    if success:
        print("✅ Database connection is working!")
        print("🎉 No fixes needed. Your chatbot should work perfectly.")
        return
    
    print(f"❌ Connection failed: {error}")
    
    # Provide solutions based on error type
    print_section("Solutions")
    
    if "authentication failed" in error.lower():
        print("🔐 Authentication Error Detected")
        print("\nPossible fixes:")
        print("1. Check your MongoDB Atlas credentials")
        print("2. Verify your connection string format")
        print("3. Ensure your database user has proper permissions")
        print("4. Try regenerating your connection string from MongoDB Atlas")
        
    elif "connection refused" in error.lower():
        print("🚫 Connection Refused")
        print("\nPossible fixes:")
        print("1. Start MongoDB locally: brew services start mongodb-community")
        print("2. Or install MongoDB: https://docs.mongodb.com/manual/installation/")
        print("3. Check if MongoDB is running on port 27017")
        
    elif "timeout" in error.lower():
        print("⏱️  Connection Timeout")
        print("\nPossible fixes:")
        print("1. Check your internet connection")
        print("2. Verify MongoDB Atlas cluster is running")
        print("3. Check firewall settings")
        
    else:
        print("❓ Unknown Error")
        print(f"Error details: {error}")
    
    # Offer memory-only mode
    print_section("Alternative: Memory-Only Mode")
    print("💡 Your chatbot works perfectly without a database!")
    print("   - All chat functionality works")
    print("   - AI responses are generated normally")
    print("   - Only conversation history won't be saved")
    
    choice = input("\nWould you like to switch to memory-only mode? (y/n): ").lower()
    
    if choice == 'y':
        # Create/update .env file to disable database
        env_content = "# MongoDB Configuration\n"
        env_content += "# Comment out or remove MONGO_URI to use memory-only mode\n"
        env_content += "# MONGO_URI=mongodb://localhost:27017\n"
        
        with open('.env', 'w') as f:
            f.write(env_content)
        
        print("✅ Switched to memory-only mode!")
        print("🔄 Restart your chatbot server to apply changes.")
    else:
        print("📝 To fix the database connection:")
        print("1. Fix the issues mentioned above")
        print("2. Or create a .env file with correct MONGO_URI")
        print("3. Or remove MONGO_URI from .env to use memory-only mode")

if __name__ == "__main__":
    asyncio.run(main())

