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

import logging
import re
import signal

from anthropic import Anthropic
from copy import copy

from common import AgentType, Timeout
from global_vars import ANTHROPIC_RESPONSE_TIMEOUT, MAX_MEMORY

logger = logging.getLogger(__name__)


class AnthropicAgent:
    """
    Implements an agent using an Anthropic LLM.
    """
    def __init__(self, args):
        # Collect the arguments and initialize the agent:
        self.agent_type = AgentType.Anthropic
        self.transient = args.get("transient", False)
        self.input_tokens_used = 0
        self.output_tokens_used = 0
        self.memory = []
        logger.info(f"Initialized an LLM agent: {self}.")

    def __str__(self):
        return (
            "AnthropicAgent("
            f"{{ transient: {self.transient}}}"
            ")"
        )

    def get_model(self):
        return "claude-opus-5-5"

    def reset(self):
        self.memory = []

    def restore_memory(self, filename):
        if self.transient:
            logger.info("Ignoring call to restore_memory() while in transient mode.")
            return

        def add_message(message):
            if re.match(r"^\s*\*User\* ", message):
                message = message.removeprefix("\n*User* ")
                self.memory.append({"role": "user", "content": message})
            elif re.match(r"^\s*\*Assistant\* ", message):
                message = message.removeprefix("\n*Assistant* ")
                self.memory.append({"role": "assistant", "content": message})

        with open(filename) as fp:
            content = fp.read()

        if matches := re.finditer(r"\n\*(Assistant|User)\* ", content):
            match_indexes = [m.start() for m in matches]
            start_index = None
            end_index = None
            while len(match_indexes) > 0:
                if start_index is None:
                    start_index = match_indexes.pop(0)
                else:
                    end_index = match_indexes.pop(0)

                if start_index is not None and end_index is not None:
                    add_message(content[start_index:end_index])
                    start_index = end_index
                    end_index = None
            if start_index is not None and end_index is None:
                add_message(content[start_index:])

    def invoke(self, message):
        signal.alarm(ANTHROPIC_RESPONSE_TIMEOUT)

        response = ""
        try:
            client = Anthropic()
            messages = copy(self.memory)
            message = {"role": "user", "content": message}
            messages.append(message)
            response = client.messages.create(
                max_tokens=20000,
                system="You are a helpful AI assistant.",
                messages=messages,
                model=self.get_model(),
            )
        except Timeout:
            logger.error(f"Timed out after {ANTHROPIC_RESPONSE_TIMEOUT}s")
            return response

        # Cancel the timeout timer:
        signal.alarm(0)

        stop_reason = response.stop_reason
        self.input_tokens_used += response.usage.input_tokens
        self.output_tokens_used += response.usage.output_tokens
        logger.info(
            f"Received response from {self.get_model()} with "
            f"stop_reason: {stop_reason}."
        )
        logger.info(
            f"This conversation has used up {self.input_tokens_used} input tokens and "
            f"{self.output_tokens_used} output tokens so far."
        )
        responses = [block.text for block in response.content if block.type == 'text']
        if len(responses) > 1:
            logger.warning(f"There was more than one ({len(responses)}) text blocks. Is that ok?")
        elif not responses:
            logger.warning("LLM did not return a response.")
            return ""

        response = '\n'.join(responses)
        response = {"role": "assistant", "content": response}

        if not self.transient:
            # Commit the new response to memory, truncating the existing memory first if we have
            # hit the limit of MAX_MEMORY:
            self.memory = self.memory[-MAX_MEMORY + 1:]
            self.memory.append(message)
            self.memory.append(response)
            if len(self.memory) >= MAX_MEMORY:
                logger.warning(
                    f"Exceeded memory limit for this agent. Forgot what happened {MAX_MEMORY} "
                    "rounds of interaction ago."
                )

        # Remove any enclosing quotes before returning the response content:
        return response['content'].strip("'").strip('"')
