##
# llm_interact - a handy tool for communicating with large language models using Python
# Copyright (C) 2025 Michael E. Cuffaro
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
##

import re
import sys

from os.path import dirname, realpath

from agent_anthropic import AnthropicAgent
from agent_ollama import OllamaAgent
from common import AgentType


def directly_interact(model, temperature, transient):
    """
    Directly interact with an LLM of the given model and temperature. If the variable, transient,
    is set to true, do not keep any memory.
    """
    print("[Initializing model {model}{temperature}{transient}]".format(
        model=model,
        temperature=f" with temperature {temperature}." if temperature else ".",
        transient=" Running in transient mode." if transient else "",
    ))

    if model == "anthropic":
        llm = AnthropicAgent({"transient": transient})
    else:
        llm = OllamaAgent({"model": model, "temperature": temperature, "transient": transient})

    def get_conversation_history():
        if llm.agent_type == AgentType.Ollama:
            conversation_log = '\n'.join(llm.memory)
        elif llm.agent_type == AgentType.Anthropic:
            conversation_log = ""
            for entry in llm.memory:
                role = entry["role"].capitalize()
                content = entry["content"].capitalize()
                conversation_log = "\n".join([conversation_log, f"*{role}* {content}"])
        return conversation_log

    def save_conversation_history(filename):
        conversation_history = get_conversation_history()
        try:
            with open(filename, "w") as fp:
                print(f"{conversation_history}", file=fp)
                print(f"[Saved to: {filename}.]")
        except Exception as exc:
            print(f"[Unable to save. Got error: {exc}]")

    def handle_user_input():
        basic_prompt = "What would you like to say now?"
        print(f"\n[{basic_prompt}]")
        while message := sys.stdin.read().strip():
            # TODO: Add system commands for more fine-grained control, like:
            # repeat the last invocation
            # delete the last n records
            # etc.

            # Handle system messages:
            if matches := re.fullmatch("(sys|system):[ ]*(.+)?", message):
                # TODO: Make these a bit easier to type (i.e., shorter). Use a grammar for parsing.
                recognized_instructions = "\n\
                sys[tem]:exit\n\
                sys[tem]:quit\n\
                sys[tem]:[good]bye\n\
                sys[tem]:save[ the] conversation history to FILE\n\
                sys[tem]:load[ the] conversation history from FILE\n\
                sys[tem]:show[ the] conversation history\n\
                sys[tem]:clear[ the] conversation history\n\
                sys[tem]:[turn ]transient mode on\n\
                sys[tem]:[turn ]transient mode off\n\
                sys[tem]:license\n\
                sys[tem]:help"

                system_message = matches.group(2)
                if (system_message is not None and system_message.casefold() in [
                        "exit", "quit", "bye", "goodbye"
                ]):
                    print("[Terminating as requested.]")
                    break
                else:
                    if not system_message or system_message == "help":
                        print(f"[The recognized system commands are:\n{recognized_instructions}]")
                    elif system_message.casefold() in ["license", "licence"]:
                        license_path = dirname(realpath(__file__))
                        with open(f"{license_path}/../LICENSE") as fp:
                            print(f"{fp.read()}")
                        print()
                        print("[What would you like to say now?]")
                    elif matches := re.fullmatch(
                            r"save([ ]+the|[ ]+our){0,1}[ ]+conversation history to ([\w.]+)",
                            system_message.casefold()
                    ):
                        if llm.transient:
                            print("[No conversation history (running in transient mode).]")
                        else:
                            if not llm.memory:
                                print("[This conversation has just started.]")
                            else:
                                save_conversation_history(matches[2])
                    elif matches := re.fullmatch(
                            r"load([ ]+the|[ ]+our){0,1}[ ]+conversation history from ([\w.]+)",
                            system_message.casefold()
                    ):
                        if llm.transient:
                            print("[No conversation history (running in transient mode).]")
                        else:
                            filename = matches[2]
                            try:
                                llm.restore_memory(filename)
                                print(f"[Loaded from {filename}]")
                            except Exception as exc:
                                print(f"[Unable to load from {filename}. Got error: {exc}.]")
                    elif re.fullmatch(r"show([ ]+the|[ ]+our){0,1}[ ]+conversation history",
                                      system_message.casefold()):
                        if llm.transient:
                            print("[No conversation history (running in transient mode).]")
                        else:
                            if not llm.memory:
                                print("[This conversation has just started.]")
                            else:
                                conversation_history = get_conversation_history()
                                print(f"Conversation history:\n---\n{conversation_history}")
                    elif re.fullmatch(r"clear([ ]+the|[ ]+our){0,1}[ ]+conversation history",
                                      system_message.casefold()):
                        if not llm.transient:
                            llm.reset()
                            print("[Conversation history cleared.]")
                        else:
                            print("[Already in transient mode.]")
                    elif re.fullmatch(r"(turn[ ]+)*transient mode on", system_message.casefold()):
                        if not llm.transient:
                            llm.reset()
                            llm.transient = True
                            print("[Transient mode is now on.]")
                        else:
                            print("[Already in transient mode.]")
                    elif re.fullmatch(r"(turn[ ]+)*transient mode off", system_message.casefold()):
                        if llm.transient:
                            llm.transient = False
                            print("[Transient mode is now off.]")
                        else:
                            print("[Transient mode is already off.]")
                    else:
                        print(
                            f"[Unrecognized system command: '{system_message}'. The recognized "
                            f"system commands are:\n{recognized_instructions}.]"
                        )
                    continue

            # If the message is not a system message, we send it to the LLM:
            print(f"\n[{model} is thinking about it ...]\n")
            response = llm.invoke(message)
            print(response)
            next_prompt = basic_prompt
            if llm.agent_type == AgentType.Anthropic:
                next_prompt = (
                    f"This conversation has used up {llm.input_tokens_used} input tokens "
                    f"and {llm.output_tokens_used} output tokens so far. {basic_prompt}"
                )
            print(f"\n[{next_prompt}]")

    print(f"[Entering interactive mode. To send a message to {llm.get_model()}, type some text ")
    print(" and then press Ctrl-D on a blank line.]")
    print("[Type 'system:help' (or 'sys:help') to see the available system commands.]")
    print("[To exit, either:")
    print("   - type 'sys(tem):exit'")
    print("   - Press Ctrl-D at a new prompt without entering any text")
    print("   - Press Ctrl-C]")

    exit_confirmed = False
    while not exit_confirmed:
        try:
            handle_user_input()
        except KeyboardInterrupt:
            pass
        if not llm.memory:
            exit_confirmed = True
        else:
            print("[Would you like to save the current session before exiting? (yes/no/cancel)]")
            reply = sys.stdin.readline().strip().casefold()
            if reply in ["y", "yes", "yep", "yup", "yeah"]:
                exit_confirmed = True
                save_conversation_history("conversation.log")
                print("[Exiting.]")
            elif reply in ["cancel"]:
                exit_confirmed = False
                handle_user_input()
            elif reply not in ["n", "no", "nope", "nah"]:
                exit_confirmed = False
                print(f"[Not a valid answer: {reply}]")
            else:
                exit_confirmed = True
                print("[Exiting.]")
