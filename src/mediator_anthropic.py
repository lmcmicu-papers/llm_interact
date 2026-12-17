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
import re
import signal

from anthropic import Anthropic
from pprint import pformat

from common import Timeout
from global_vars import ANTHROPIC_RESPONSE_TIMEOUT, MAX_MEMORY, DEFAULT_REPHRASE_RATIO
from mediator import MediatorType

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
            logger.info("INVOKING AN ANTHROPIC CLIENT!!")
            messages = []
            for record in self.memory:
                if matches := re.match(r"\*Human\*:(.+)?\*AI\*:(.+?)", record):
                    messages.append({
                        "role": "user",
                        "content": matches[1],
                    })
                    messages.append({
                        "role": "assistant",
                        "content": matches[2],
                    })
                else:
                    logger.warning(f"Record has illegal format: {record}. Ignoring")

            # logger.info(f"MESSAGES: {messages}")

            messages.append({
                "role": "user",
                "content": message,
            })
            client = Anthropic()
            response = client.messages.create(
                max_tokens=1024,
                system="You are a helpful AI assistant.",
                messages=messages,
                model="claude-opus-5-5"
            )
        except Timeout:
            logger.error(f"Timed out after {ANTHROPIC_RESPONSE_TIMEOUT}s")
            return response

        # Cancel the timeout timer:
        signal.alarm(0)

        # TODO: You are here.

        logger.info(f"THE RESPONSE IS: {pformat(response)}")

        # Remove any enclosing quotes:
        response = response.content.strip("'").strip('"')

        # Commit the new response to memory, truncating the existing memory first if we have
        # hit the limit of MAX_MEMORY:
        self.memory = self.memory[-MAX_MEMORY + 1:]
        self.memory.append(f"*Human*: {message}\n*AI*: {response}")
        if len(self.memory) >= MAX_MEMORY:
            logger.warning(
                f"Exceeded memory limit for this LLM. Forgetting what happened {MAX_MEMORY} "
                "rounds of interaction ago."
            )

        return response
