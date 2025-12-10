#!/usr/bin/env python3
"""
Setup script for Groq API configuration
This script helps you configure your Groq API key and test the connection.
"""

import os
import sys

def test_groq_connection():
    """Test if the Groq API key is working"""
    try:
        from groq import Groq
        
        # Get API key from environment
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key:
            print("❌ GROQ_API_KEY environment variable is not set")
            return False
            
        # Test the connection
        client = Groq(api_key=api_key)
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": "Hello, this is a test."}],
            max_tokens=10,
            temperature=0.1
        )
        
        print("✅ Groq API connection successful!")
        print(f"Response: {response.choices[0].message.content}")
        return True
        
    except Exception as e:
        print(f"❌ Groq API connection failed: {e}")
        return False

def main():
    print("🔧 Groq API Setup Helper")
    print("=" * 40)
    
    # Check current environment variable
    current_key = os.getenv("GROQ_API_KEY", "").strip()
    if current_key:
        print(f"Current GROQ_API_KEY: {current_key[:10]}...{current_key[-4:]}")
    else:
        print("GROQ_API_KEY is not set")
    
    print("\n📋 Instructions:")
    print("1. Get your API key from: https://console.groq.com/keys")
    print("2. Set the environment variable:")
    print("   Windows: setx GROQ_API_KEY \"your_api_key_here\"")
    print("   Linux/Mac: export GROQ_API_KEY=\"your_api_key_here\"")
    print("3. Restart your terminal/command prompt")
    print("4. Run this script again to test the connection")
    
    if current_key:
        print("\n🧪 Testing current API key...")
        test_groq_connection()
    else:
        print("\n⚠️  Please set your GROQ_API_KEY first")

if __name__ == "__main__":
    main()

