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

from anthropic import Anthropic
from copy import copy

from common import Timeout
from global_vars import ANTHROPIC_RESPONSE_TIMEOUT, MAX_MEMORY, DEFAULT_REPHRASE_RATIO
from mediator import MediatorType
from pprint import pformat

logger = logging.getLogger(__name__)


class Mediator_Anthropic:
    """
    Implements a mediator using an Anthropic LLM.
    """
    def __init__(self, args):
        # Collect the arguments and initialize the mediator:
        rephrase_ratio = args.get("rephrase_ratio") or DEFAULT_REPHRASE_RATIO
        logger.info(
            f"Initializing LLM mediator of type Anthropic with rephrase ratio {rephrase_ratio} ..."
        )
        self.mediator_type = MediatorType.Anthropic
        self.rephrase_ratio = rephrase_ratio
        self.memory = []

    def get_model(self):
        return "claude-opus-5-5"

    def reset(self):
        self.memory = []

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
                model="claude-opus-5-5"
            )
        except Timeout:
            logger.error(f"Timed out after {ANTHROPIC_RESPONSE_TIMEOUT}s")
            return response

        # Cancel the timeout timer:
        signal.alarm(0)

        stop_reason = response.stop_reason
        logger.info(
            f"Received response from Anthropic {self.get_model()} with "
            f"stop_reason: {stop_reason}"
        )
        logger.info(f"Usage: {pformat(response.usage)}")
        content = response.content
        responses = [block.text for block in content if block.type == 'text']
        if len(responses) > 1:
            logger.warning(f"There was more than one ({len(responses)}) text blocks. Is that ok?")
        elif not responses:
            logger.warning("LLM did not return a response.")
            return ""

        response = '\n'.join(responses)
        response = {"role": "assistant", "content": response}

        # Commit the new response to memory, truncating the existing memory first if we have
        # hit the limit of MAX_MEMORY:
        self.memory = self.memory[-MAX_MEMORY + 1:]
        self.memory.append(message)
        self.memory.append(response)
        if len(self.memory) >= MAX_MEMORY:
            logger.warning(
                f"Exceeded memory limit for this LLM. Forgot what happened {MAX_MEMORY} "
                "rounds of interaction ago."
            )

        # Remove any enclosing quotes before returning the response content:
        return response['content'].strip("'").strip('"')
