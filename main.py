import os
import argparse
import sys

from dotenv import load_dotenv
from google import genai
from google.genai import types
from prompts import system_prompt
from call_function import available_functions, call_function


def main():
    parser = argparse.ArgumentParser(description="AI Code Assistant")
    parser.add_argument("user_prompt", type=str, help="Prompt to send to Gemini")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose output")
    args = parser.parse_args()
    
    load_dotenv()
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable not set")

    client = genai.Client(api_key=api_key)
    messages = [types.Content(role="user", parts=[types.Part(text=args.user_prompt)])]
    generate_content(client, messages, user_prompt=args.user_prompt, verbose=args.verbose)

def generate_content(client, messages, user_prompt="", verbose=False):
    for _ in range(20):
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=messages,
            config=types.GenerateContentConfig(tools=[available_functions],system_instruction=system_prompt),
        )
        if response.candidates:
            for candidate in response.candidates:
                messages.append(candidate.content)
        if not response.usage_metadata:
            raise RuntimeError("Gemini API response appears to be malformed")
        if verbose:
            print(f"User prompt: {user_prompt}")
            print(f"Prompt tokens: {response.usage_metadata.prompt_token_count}")
            print(f"Response tokens: {response.usage_metadata.candidates_token_count}")
        if response.function_calls:
            function_responses =[]
            for function_call in response.function_calls:
                print(f"Calling function: {function_call.name}({function_call.args})")
                function_call_result = call_function(function_call, verbose=verbose)
                if len(function_call_result.parts) == 0:
                    raise Exception("Function call returned no parts")
                if function_call_result.parts[0].function_response is None:
                    raise Exception("Function call returned no function response")
                if function_call_result.parts[0].function_response.response is None:
                    raise Exception("Function call returned no response")
                function_responses.append(function_call_result.parts[0])
                if verbose:
                    print(f"-> {function_call_result.parts[0].function_response.response}")
                messages.append(types.Content(role="user", parts=function_responses))               
        else:
            print(f"Response:\n{response.text}")
            return
    print("Max iterations reached without final response.")
    sys.exit(1)
    

if __name__ == "__main__":
    main()
    