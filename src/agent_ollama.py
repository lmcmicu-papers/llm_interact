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

from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage, SystemMessage

from common import AgentType, Timeout, generate_context_message
from global_vars import DEFAULT_AGENT_TEMPERATURE, DEFAULT_MEDIATOR_OLLAMA_MODEL, \
    MAX_MEMORY, OLLAMA_RESPONSE_TIMEOUT

logger = logging.getLogger(__name__)


class OllamaAgent:
    """
    Implements an agent using an Ollama LLM.
    """
    def __init__(self, args):
        # Collect the arguments and initialize the OllamaAgent:
        self.agent_type = AgentType.Ollama
        self.model = args.get("model") or DEFAULT_MEDIATOR_OLLAMA_MODEL
        self.temperature = args.get("temperature") or DEFAULT_AGENT_TEMPERATURE
        self.transient = args.get("transient") if args.get("transient") is not None else False
        self.memory = []
        self.client = init_chat_model(f"ollama:{self.model}", temperature=self.temperature)
        logger.info(f"Initialized an LLM agent: {self}")

    def __str__(self):
        return (
            "OllamaAgent("
            f"{{ model: {self.model}, temperature: {self.temperature}, "
            f"transient: {self.transient}}}"
            ")"
        )

    def get_model(self):
        return self.model

    def get_temperature(self):
        return self.temperature

    def reset(self):
        self.memory = []

    def restore_memory(self, filename):
        if self.transient:
            logger.info("Ignoring call to restore_memory() while in transient mode.")
            return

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
                    self.memory.append(content[start_index:end_index])
                    start_index = end_index
                    end_index = None
            if start_index is not None and end_index is None:
                self.memory.append(content[start_index:])

    def invoke(self, message):
        # Add a timeout:
        signal.alarm(OLLAMA_RESPONSE_TIMEOUT)

        response = ""
        try:
            context_message = generate_context_message(self.memory)
            response = self.client.invoke([
                SystemMessage(context_message),
                HumanMessage(message),
            ])
        except Timeout:
            logger.error(f"Timed out after {OLLAMA_RESPONSE_TIMEOUT}s")
            return response

        # Cancel the timeout timer:
        signal.alarm(0)

        # Remove any enclosing quotes:
        response = response.content.strip("'").strip('"')
        logger.info(f"Received a response from {self.get_model()}.")

        if not self.transient:
            # Commit the new response to memory, truncating the existing memory first if we have
            # hit the limit of MAX_MEMORY:
            self.memory = self.memory[-MAX_MEMORY + 1:]
            self.memory.append(f"*User* {message}")
            self.memory.append(f"*Assistant* {response}")
            if len(self.memory) >= MAX_MEMORY:
                logger.warning(
                    f"Exceeded memory limit for this LLM. Forgetting what happened {MAX_MEMORY} "
                    "rounds of interaction ago."
                )

        return response
