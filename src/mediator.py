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
import random
import re
import sys

from textwrap import indent

from common import AgentType, ResponseCode
from global_vars import DEFAULT_MEDIATOR_TYPE, DEFAULT_REPHRASE_RATIO

logger = logging.getLogger(__name__)


class Mediator:
    """
    Abstract representation of a mediator.
    """
    def __init__(self, args):
        mediator_type = args.get("mediator_type", "")
        if mediator_type.casefold() == "trivial":
            self.mediator_type = AgentType.Trivial
            self.trivial = Mediator_Trivial()
        else:
            # The specific type of LLM will be determined by the constructor for Mediator_LLM()
            self.llm = Mediator_LLM(args)
            self.mediator_type = self.llm.mediator_type

    def reset(self):
        if self.mediator_type == AgentType.Trivial:
            return self.trivial.reset()
        else:
            return self.llm.reset()

    def get_model(self):
        if self.mediator_type != AgentType.Trivial:
            return self.llm.get_model()

    def classify_variants(self, label, instructions, variants, num_variants):
        if self.mediator_type == AgentType.Trivial:
            return self.trivial.classify_variants(variants)
        else:
            return self.llm.classify_variants(label, instructions, variants, num_variants)

    def invoke(self, message):
        if self.mediator_type == AgentType.Trivial:
            return self.trivial.invoke(message)
        else:
            return self.llm.invoke(message)

    def rephrase(self, message):
        if self.mediator_type == AgentType.Trivial:
            return self.trivial.rephrase(message)
        else:
            return self.llm.rephrase(message)

    def interpret_response(self, claim, response):
        if self.mediator_type == AgentType.Trivial:
            return self.trivial.interpret_response(claim, response)
        else:
            return self.llm.interpret_response(claim, response)


class Mediator_Trivial:
    """Implements a mediator trivially"""
    def __init__(self):
        self.mediator_type = AgentType.Trivial
        logger.info(
            "Initializing trivial mediator ..."
        )

    def reset(self):
        pass

    def invoke(self, message):
        return message

    def classify_variants(self, variants):
        return variants

    def rephrase(self, message):
        random_number = random.choice(range(0, 1000))
        rephrased_message = f"{message.rstrip('.')} and {random_number} = {random_number}."
        logger.info(f"The mediator has rephrased the message to '{rephrased_message}'")
        return rephrased_message

    def interpret_response(self, message, response):
        return random.choice([choice for choice in ResponseCode.__iter__()])


class Mediator_LLM:
    """
    Implements a mediator using an LLM.
    """
    def __init__(self, args):
        self.rephrase_ratio = args.get("rephrase_ratio") or DEFAULT_REPHRASE_RATIO
        mediator_str_type = args.get("mediator_type") or DEFAULT_MEDIATOR_TYPE
        if mediator_str_type.casefold() == "ollama":
            # By deferring the import the ollama dependency effectively becomes optional:
            from agent_ollama import OllamaAgent

            self.mediator_type = AgentType.Ollama
            # We need to rename some arguments:
            args["model"] = args.get("mediator_model")
            args["temperature"] = args.get("mediator_temperature")
            self.llm = OllamaAgent(args)
        elif mediator_str_type.casefold() == "anthropic":
            # By deferring the import the anthropic dependency effectively becomes optional:
            from agent_anthropic import AnthropicAgent

            self.mediator_type = AgentType.Anthropic
            self.llm = AnthropicAgent(args)
        else:
            logger.error(f"Unsupported mediator type: {mediator_str_type}")
            return None
        # The specific model is assigned by the agent's constructor. We just copy that here:
        self.model = self.llm.get_model()

    def classify_variants(self, label, instructions, variants, num_variants):
        with open("data/mediator_prune_message.txt") as fp:
            mediator_message = fp.read()
            if not mediator_message:
                logger.error("Could not read variation classification prompt")
                sys.exit(1)

            instructions = indent(instructions, "> ")
            variants = indent("{}".format("\n".join(variants)), "> ")
            mediator_message = mediator_message.format(
                label=label,
                num_variants=num_variants,
                instructions=instructions,
                variants=variants,
            )

            logger.info(f"Sending mediator {self.get_model()} the message: {mediator_message}")
            response = self.invoke(mediator_message)
            # Split the response by newline and return all the lines that have word
            # characters in them:
            classified_variants = [
                line for line in response.split('\n') if not re.fullmatch(r"[^\w]*", line)
            ]
            # Filter out lines that do not begin with a number as well:
            classified_variants = [
                line for line in classified_variants if re.match(r"^\s*\d+", line)
            ]
            return classified_variants

    def rephrase(self, sentence):
        with open("data/mediator_rephrase_message.txt") as fp:
            mediator_variation_context = fp.read()
            if (random.choice(range(1, 11)) / 10) <= self.rephrase_ratio:
                logger.info("The mediator has decided to rephrase.")
                rephrased_sentence = self.invoke(
                    f"{mediator_variation_context} The sentence is: '{sentence}'"
                )
            else:
                logger.info("The mediator has decided not to rephrase.")
                rephrased_sentence = sentence
            return [rephrased_sentence]

    def interpret_response(self, claim, response):
        with open("data/mediator_interpret_response_message.txt") as fp:
            mediator_response_context = fp.read()
            logger.info("Asking the mediator to interpret the response.")
            mediator_response = self.invoke(
                f"{mediator_response_context} The claim, X, is '{claim}'. "
                f"The response is '{response}'"
            )
            mediator_response_lc = mediator_response.casefold().lstrip()
            if mediator_response_lc.startswith("strong agree"):
                return ResponseCode.HardAgree
            elif mediator_response_lc.startswith("weak agree"):
                return ResponseCode.SoftAgree
            elif mediator_response_lc.startswith("weak disagree"):
                return ResponseCode.SoftDisagree
            elif mediator_response_lc.startswith("strong disagree"):
                return ResponseCode.HardDisagree
            elif mediator_response_lc.startswith("other"):
                return ResponseCode.Other
            else:
                return ResponseCode.Unrecognized

    def get_model(self):
        return self.llm.get_model()

    def get_temperature(self):
        if self.mediator_type == AgentType.Ollama:
            return self.llm.get_temperature()

    def reset(self):
        self.llm.reset()

    def invoke(self, message):
        response = self.llm.invoke(message)
        logger.info(f"Received response from mediator {self.model}: {response}")
        return response
