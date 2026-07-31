bat
     @echo off
     call ..\env_lang\Scripts\activate.bat
     uvicorn skill_agent.app:app --reload --host 127.0.0.1 --port 8000