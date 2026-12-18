##
# llm_interact - a handy tool for communicating with LLM models using Python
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
import signal

from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage, SystemMessage

from common import AgentType, Timeout, generate_context_message
from global_vars import DEFAULT_MEDIATOR_TEMPERATURE, DEFAULT_MEDIATOR_OLLAMA_MODEL, \
    MAX_MEMORY, OLLAMA_RESPONSE_TIMEOUT

logger = logging.getLogger(__name__)


class OllamaAgent:
    """
    Implements an agent using an Ollama LLM.
    """
    def __init__(self, args):
        # Collect the arguments and initialize the OllamaAgent:
        logger.info(f"Initializing LLM agent of type Ollama with args: {args}")
        self.agent_type = AgentType.Ollama
        self.model = args.get("model") or DEFAULT_MEDIATOR_OLLAMA_MODEL
        self.temperature = args.get("temperature") or DEFAULT_MEDIATOR_TEMPERATURE
        self.transient = args.get("transient", False)
        self.memory = []
        self.client = init_chat_model(f"ollama:{self.model}", temperature=self.temperature)

    def get_model(self):
        return self.model

    def get_temperature(self):
        return self.temperature

    def reset(self):
        self.memory = []

    def invoke(self, message):
        # Add a timeout:
        signal.alarm(OLLAMA_RESPONSE_TIMEOUT)

        response = ""
        try:
            all_memory = '\n'.join(self.memory)
            response = self.client.invoke([
                SystemMessage(generate_context_message(all_memory)),
                HumanMessage(message),
            ])
        except Timeout:
            logger.error(f"Timed out after {OLLAMA_RESPONSE_TIMEOUT}s")
            return response

        # Cancel the timeout timer:
        signal.alarm(0)

        # Remove any enclosing quotes:
        response = response.content.strip("'").strip('"')

        if not self.transient:
            # Commit the new response to memory, truncating the existing memory first if we have
            # hit the limit of MAX_MEMORY:
            self.memory = self.memory[-MAX_MEMORY + 1:]
            self.memory.append(f"*Human*: {message}")
            self.memory.append(f"*Assistant*: {response}")
            if len(self.memory) >= MAX_MEMORY:
                logger.warning(
                    f"Exceeded memory limit for this LLM. Forgetting what happened {MAX_MEMORY} "
                    "rounds of interaction ago."
                )

        return response
