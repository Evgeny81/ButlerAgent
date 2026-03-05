import json
import dotenv
import os
from openai import OpenAI

dotenv.load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
)

WARDROBE = {
    "blue sweater": "dirty",
    "brown jacket": "dirty",
}

MAX_ITERATIONS = 5
TOOLS_REGISTRY = [
    {
        "type": "function",
        "name": "check_weather",
        "description": "Check current weather",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "type": "function",
        "name": "get_wardrobe_items",
        "description": "Lists all clothing items in the wardrobe with their status (clean/dirty)",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "type": "function",
        "name": "wash_clothing",
        "description": "Washes a dirty clothing item, changing its status to clean",
        "parameters": {
            "type": "object",
            "required": ["item_name"],
            "properties": {
                "item_name": {
                    "type": "string", "description": "Name of the clothing item to wash"
                }
            }
        },
    },
]


def check_weather():
    return "Cold, rainy"


def wash_clothing(item_name):
    if item_name not in WARDROBE:
        return f"Item '{item_name}' not found in wardrobe"

    if WARDROBE[item_name] == "clean":
        return f"{item_name} is already clean"

    WARDROBE[item_name] = "clean"
    return f"{item_name} is washed"


def get_wardrobe_items():
    parts = [f"Item {name} is {status}" for name, status in WARDROBE.items()]
    return "; ".join(parts)


TOOL_NAME_TO_FUNC = {
    "check_weather": check_weather,
    "wash_clothing": wash_clothing,
    "get_wardrobe_items": get_wardrobe_items,
}

SYSTEM_PROMPT = """
You are a helpful assistant, your goal is to help user.
You have an access to the wardrobe and weather.
Don't ask for permission to do the task, just do everything you can to help user.
"""

MODEL_NAME = "gpt-4o-mini"

def execute_tool(tool_call_dict):
    name = tool_call_dict["name"]
    call_id = tool_call_dict["call_id"]

    args = json.loads(tool_call_dict.get("arguments") or "{}")

    print(f'[ACT]: Calling "{name}" with arguments {args}')
    func = TOOL_NAME_TO_FUNC[name]
    result = func(**args)
    print(f"[OBSERVE]: Result {result}")

    return {
        "type": "function_call_output",
        "call_id": call_id,
        "output": result,
    }

def agent_loop(user_query, system_prompt, tools, history=None):
    print("[ENTERING AGENT LOOP]")

    if history is None:
        history = []

    # добавляем новый user message в общий контекст
    history.append({"role": "user", "content": user_query})

    for _ in range(MAX_ITERATIONS):
        resp = client.responses.create(
            model=MODEL_NAME,
            instructions=system_prompt,
            input=history,
            tools=tools,
        )

        output_items = [item.model_dump() for item in resp.output]

        # THINK-лог: какие типы items вернула модель
        item_types = []
        for it in output_items:
            t = it.get("type")
            if t == "function_call":
                item_types.append("ResponseFunctionToolCall")
            elif t == "message":
                item_types.append("ResponseOutputMessage")
            else:
                item_types.append(str(t))
        print(f"[THINK]: Model decided to return these items: {item_types}")

        tool_calls = [it for it in output_items if it.get("type") == "function_call"]

        # если вызовов инструментов нет — это финальный ответ
        if not tool_calls:
            print("[EXITING AGENT LOOP]")
            # важно: дописываем output_items в историю, чтобы контекст копился
            history += output_items
            return resp.output_text, history

        # добавляем то, что вернула модель (включая function_call)
        history += output_items

        # выполняем ВСЕ tool calls
        for tc in tool_calls:
            history.append(execute_tool(tc))

    print("[EXITING AGENT LOOP]")
    return "I couldn't finish in time.", history


def main():
    history = []

    while True:
        user_message = input("[USER]: ").strip()

        if user_message.lower() in {"q", "quit", "exit"}:
            break

        response, history = agent_loop(user_message, SYSTEM_PROMPT, TOOLS_REGISTRY, history=history)
        print(f"[ASSISTANT]: {response}")

if __name__ == "__main__":
    main()
