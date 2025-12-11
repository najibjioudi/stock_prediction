import asyncio
import sys
import json
import os
import tempfile
import speech_recognition as sr
from gtts import gTTS
from playsound import playsound
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
import ollama

# Configuration
MODEL_NAME = "llama3"  # or "qwen2.5:14b"
SERVER_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stock_server.py")

# -----------------------------
# Audio Functions
# -----------------------------
def speak_text(text: str):
    """
    Convert text to speech using gTTS, play it in Python, and delete after playing.
    """
    try:
        tts = gTTS(text=text, lang='en')
        temp_path = os.path.join(tempfile.gettempdir(), "temp_agent_response.mp3")
        tts.save(temp_path)
        
        try:
            playsound(temp_path)
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)
    except Exception as e:
        print(f"Error in TTS: {e}")

def get_voice_input() -> str:
    recognizer = sr.Recognizer()
    recognizer.energy_threshold = 300
    recognizer.pause_threshold = 0.7
    with sr.Microphone() as source:
        print("\nListening... Please speak now.")
        try:
            audio = recognizer.listen(source, timeout=5, phrase_time_limit=10)
            text = recognizer.recognize_google(audio)
            print(f"You said: {text}")
            return text
        except sr.WaitTimeoutError:
            print("Listening timed out.")
            return ""
        except sr.UnknownValueError:
            print("Sorry, I could not understand your speech.")
            return ""
        except sr.RequestError as e:
            print(f"Speech recognition error: {e}")
            return ""

async def run_agent():
    print(f"Starting Agent with model: {MODEL_NAME}")
    print(f"Connecting to MCP Server at: {SERVER_SCRIPT}")

    # Start the MCP server as a subprocess
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[SERVER_SCRIPT],
        env=None
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            # Initialize the connection
            await session.initialize()
            
            # List available tools
            tools = await session.list_tools()
            tool_definitions = [
                {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.inputSchema
                } for tool in tools.tools
            ]

            print(f"Connected! Available tools: {[t.name for t in tools.tools]}")
            
            # System prompt to instruct the LLM
            system_prompt = f"""You are a smart stock trading assistant.
            You have access to the following tools to help answer user questions:
            {json.dumps(tool_definitions, indent=2)}

            IMPORTANT: To use a tool, you must respond with ONLY a JSON object in this exact format:
            {{
                "tool": "tool_name",
                "arguments": {{ "arg_name": "value" }}
            }}

            Example:
            User: "Predict AAPL for 10 days"
            You: {{ "tool": "predict_stock_price", "arguments": {{ "symbol": "AAPL", "days": 10 }} }}

            If you do not need to use a tool, respond normally in plain text.
            """

            messages = [{"role": "system", "content": system_prompt}]

            # Initial mode selection
            current_mode = 'text'
            while True:
                try:
                    setup_mode = input("\nChoose input mode - text (t) or voice (v) [default: t]: ").lower().strip()
                    if setup_mode in ['v', 'voice']:
                        current_mode = 'voice'
                        break
                    elif setup_mode in ['t', 'text', '']:
                        current_mode = 'text'
                        break
                    else:
                        print("Invalid mode. Please use 't' or 'v'.")
                except KeyboardInterrupt:
                    return

            print(f"Entering {current_mode} mode. Type/say 'mode' to switch, 'exit' to quit.")

            while True:
                try:
                    # Get Input based on mode
                    user_input = ""
                    if current_mode == 'voice':
                        user_input = get_voice_input()
                        if not user_input:
                            continue
                    else:
                         user_input = input("\nUser: ")

                    # Check for commands
                    clean_input = user_input.lower().strip()
                    if clean_input in ['exit', 'quit']:
                        print("Goodbye!")
                        break
                    
                    if clean_input == 'mode':
                        if current_mode == 'text':
                            current_mode = 'voice'
                            print("Switched to VOICE mode.")
                        else:
                            current_mode = 'text'
                            print("Switched to TEXT mode.")
                        continue
                    
                    messages.append({"role": "user", "content": user_input})
                    
                    # 1. Get initial response from Ollama
                    response = ollama.chat(model=MODEL_NAME, messages=messages)
                    content = response['message']['content']
                    
                    # 2. Check if the response is a tool call (JSON)
                    tool_call = None
                    try:
                        # Find the first '{' and last '}' to extract JSON if there's extra text
                        start = content.find('{')
                        end = content.rfind('}')
                        if start != -1 and end != -1:
                            json_str = content[start:end+1]
                            parsed = json.loads(json_str)
                            if "tool" in parsed and "arguments" in parsed:
                                tool_call = parsed
                    except Exception:
                        pass

                    if tool_call:
                        print(f"\n[Agent] 🛠️  Calling tool: {tool_call['tool']} with {tool_call['arguments']}...")
                        
                        # Execute the tool via MCP
                        try:
                            result = await session.call_tool(tool_call['tool'], arguments=tool_call['arguments'])
                            
                            # The result content is a list of TextContent or ImageContent
                            # We assume text for now
                            tool_output = result.content[0].text
                            
                            print(f"[Agent] ✅ Tool output received.")
                            print(tool_output)

                            # Add the interaction to history
                            messages.append({"role": "assistant", "content": content})
                            messages.append({"role": "user", "content": f"Tool Output: {tool_output}\n\nBased on this tool output, please provide a response in this exact format:\n1. A 1-sentence summary recommendation (e.g., 'You should invest because...').\n2. A clear list of the future days and their predicted prices.\n\nIMPORTANT: Do NOT include or repeat the raw JSON data in your response."})
                            
                            # 3. Get final answer from Ollama
                            final_response = ollama.chat(model=MODEL_NAME, messages=messages)
                            final_content = final_response['message']['content']
                            print(f"\nAgent: {final_content}")
                            if current_mode == 'voice':
                                speak_text(final_content)
                            messages.append(final_response['message'])
                            
                        except Exception as e:
                            print(f"[Agent] ❌ Tool execution failed: {e}")
                            messages.append({"role": "assistant", "content": content})
                            messages.append({"role": "user", "content": f"Tool execution failed: {e}. Please inform the user."})
                            err_response = ollama.chat(model=MODEL_NAME, messages=messages)
                            print(f"\nAgent: {err_response['message']['content']}")
                            if current_mode == 'voice':
                                speak_text(err_response['message']['content'])
                            messages.append(err_response['message'])

                    else:
                        # No tool call, just print the response
                        print(f"\nAgent: {content}")
                        if current_mode == 'voice':
                            speak_text(content)
                        messages.append(response['message'])
                        
                except KeyboardInterrupt:
                    break
                except Exception as e:
                    print(f"\n[Error] {e}")

if __name__ == "__main__":
    asyncio.run(run_agent())
