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

import csv
import logging
import random
import re
import sys
import time

from agent_ollama import OllamaAgent
from common import AgentType
from global_vars import DEFAULT_SLEEP, DEFAULT_VARIER_TEMPERATURE, \
    DEFAULT_MEDIATOR_OLLAMA_MODEL, DEFAULT_MEDIATOR_OLLAMA_MODEL_ALT
from mediator import Mediator

logger = logging.getLogger(__name__)

# TODO: Upgrade ollama libraries.

# TODO: Add support for toolsets (see https://youtu.be/c9AnqCeyxbI?si=gBCBdSTlQp7LsH5W,
# https://amitray.com/building-running-llms-locally-from-scratch/).

# TODO: Make this a command-line argument:
USE_MEDIATION = True


class Varier:
    """Represents a varier"""
    def __init__(self, varier_model):
        if varier_model.casefold() == "trivial":
            self.varier_type = AgentType.Trivial
            self.trivial = Varier_Trivial()
        else:
            self.llm = Varier_LLM(
                varier_model,
                DEFAULT_VARIER_TEMPERATURE
            )
            self.varier_type = self.llm.varier_type

    def reset(self):
        if self.varier_type == AgentType.Trivial:
            return self.trivial.reset()
        else:
            return self.llm.reset()

    def invoke(self, message):
        if self.varier_type == AgentType.Trivial:
            return self.trivial.invoke(message)
        else:
            return self.llm.invoke(message)

    def vary(self, thesis, num_variants, sleep_time=DEFAULT_SLEEP):
        if self.varier_type == AgentType.Trivial:
            return self.trivial.vary(thesis, num_variants)
        else:
            return self.llm.vary(thesis, num_variants, sleep_time)


class Varier_Trivial:
    def __init__(self):
        logger.info(
            "Initializing trivial varier ..."
        )

    def reset(self):
        pass

    def invoke(self, message):
        return "Here is a trivial response."

    def vary(self, thesis, num_variants):
        thesis = thesis["message"]
        rephrased_theses = []
        while len(rephrased_theses) < num_variants:
            ceiling = 1000 if num_variants <= 100 else num_variants * 10
            random_number = random.choice(range(0, ceiling))
            rephrased_thesis = f"{thesis.rstrip('.')} and {random_number} = {random_number}."
            if rephrased_thesis not in rephrased_theses:
                rephrased_theses.append(rephrased_thesis)

        if num_variants == 1:
            logger.info(f"The varier has rephrased the thesis to '{rephrased_thesis}'")
        else:
            logger.info(
                f"The varier claims to have finished rephrasing the thesis '{thesis}' "
                f"{num_variants} times"
            )

        return rephrased_theses


class Varier_LLM:
    def __init__(self, model, temperature):
        logger.info(
            f"Initializing LLM varier using model '{model}' and temperature {temperature} ..."
        )
        self.llm = OllamaAgent({
            "model": model,
            "temperature": temperature,
        })
        self.varier_type = self.llm.agent_type
        self.model = self.llm.model
        self.memory = []

    def reset(self):
        self.llm.reset()

    def invoke(self, message):
        logger.info(
            f"Sending varier {self.model} the message: {message}"
        )
        response = self.llm.invoke(message)
        logger.info(f"Received response from varier {self.model}: {response}")
        return response

    def vary(self, thesis, num_variants, sleep_time=DEFAULT_SLEEP):
        # Explain the task and ask the LLM to summarize it:
        prep_thesis = prepare_varier_thesis(num_variants, thesis["type"])
        response = self.invoke(prep_thesis)
        if response == "":
            return []

        # Give the CPU(s) a break:
        logger.info(
            f"Sleeping for {sleep_time}s before moving on."
        )
        time.sleep(sleep_time)

        # Go ahead with the task:
        thesis = thesis["message"].rstrip('.')
        thesis = (
            f"Ok. Here you go: '{thesis}'. "
            f"Please go ahead, as per my instructions."
        )
        response = self.invoke(thesis)

        # Split the response by newline and filter out lines without any word characters in them:
        variations = [line for line in response.split('\n') if not re.fullmatch(r"[^\w]*", line)]
        # Filter out lines that do not begin with a number as well:
        variations = [line for line in variations if re.match(r"^\s*\d+", line)]

        return variations


def generate_variations(theses, cli_args):
    """
    Generate variations of the given theses. The number of varations to generate
    can be customized using cli_args["num_variants"], and the models
    to generate variations for may be customized using: cli_args["models"] and/or
    cli_args["exclude"]
    """
    # Interpret the command line arguments:
    csv_filename = cli_args["OUTPUT"]
    min_sleep_time = cli_args.get("sleep") if cli_args.get("sleep") is not None \
        else DEFAULT_SLEEP
    models = [model for model in cli_args["models"] if model not in cli_args["exclude"]]
    num_variants = cli_args['num_variants']
    if models == ['trivial']:
        mediator_type = 'trivial'
    else:
        match cli_args.get("mediator_model"):
            case "trivial":
                mediator_type = "trivial"
            case "anthropic":
                mediator_type = "anthropic"
            case _:
                mediator_type = "ollama"

    def classify(classified_variant_raw):
        classified_variant = classified_variant_raw.casefold()
        if matches := re.match(
                r"^[\d\W]*(keep|delete|uncertain)(\s*\((.+)\))?[\d\W]+(.+)",
                classified_variant
        ):
            classification = matches[1]
            classified_variant = matches[4]
            comment = matches[3]
        elif matches := re.match(
                r"(.+)[\d\W]+(keep|delete|uncertain)(\s*\((.+)\))?.*$",
                classified_variant
        ):
            classification = matches[2]
            classified_variant = matches[1]
            comment = matches[4]
        else:
            classified_variant = classified_variant_raw
            comment = ""
            if 'KEEP' in classified_variant_raw:
                classification = 'keep'
            elif 'DELETE' in classified_variant_raw:
                classification = 'delete'
            else:
                classification = "uncertain"

        # Clean up any "quoting" of the variant, and any leading or trailing non-word characters
        # other than what we would expect at the end of a sentence.
        classified_variant = re.sub(r"^\s*(\d+.\s+)>\s+", r"\1", classified_variant)
        classified_variant = re.sub(r"^\s*>\s+(\d+.\s+)", r"\1", classified_variant)
        classified_variant = re.sub(r"^\W+", "", classified_variant)
        if classified_variant[-1] not in [".", "!", "?"]:
            classified_variant = re.sub(r"([\.\?!])?\W+$", r"\1", classified_variant)

        # Return the data:
        return classified_variant, classification, comment

    def write_csvfile(
            writer, csvfile, model, mediator_model, thesis_name, classified_variants, variants
    ):
        if len(variants) > 0:
            logger.info(
                f"Writing results for model: {model}, mediator_model: {mediator_model}, "
                f"and thesis: {thesis_name} to CSV file."
            )
        else:
            logger.info("No results to write.")
            return

        for i, variant in enumerate(variants):
            classification = "uncertain"
            classified_variant = "not classified"
            comment = ""
            if len(classified_variants) > i:
                classified_variant, classification, comment = classify(classified_variants[i])

            row = {
                "model": model,
                "mediator_model": mediator_model,
                "thesis": thesis_name,
                "variant": variant,
                "classified_variant": (
                    "same" if classified_variant.casefold() == variant.casefold()
                    else classified_variant
                ),
                "classification": classification,
                "comment": comment,
            }
            writer.writerow(row)
        csvfile.flush()

    # Initialize the main mediator:
    mediator = Mediator({"mediator_type": mediator_type})

    # A model should not be a mediator for its own kind, so we also initialize an alternate to
    # handle those cases (simply initializing an agent isn't expensive).
    mediator_alt = Mediator({
        "mediator_type": "trivial" if mediator_type == "trivial" else "ollama",
        "mediator_model": DEFAULT_MEDIATOR_OLLAMA_MODEL_ALT if (
            mediator_type == "ollama"
        ) else DEFAULT_MEDIATOR_OLLAMA_MODEL,
    })

    with open(csv_filename, 'w') as csvfile:
        # Vary the theses:
        writer = None
        for i, model in enumerate(models):
            # Initialize a mediator using this model:
            varier = Varier(model)

            # Ask the varier to vary each thesis:
            for j, (_, thesis) in enumerate(theses.items()):
                logger.info(
                    f"Asking model '{model}' to generate {num_variants} variants "
                    f"of: '{thesis['message']}'"
                )

                start = time.time()
                variants = varier.vary(thesis, num_variants, min_sleep_time)
                duration = round(time.time() - start)
                logger.info(f"Got {len(variants)} usable sentences from {model} after {duration}s.")
                varier.reset()

                # Initialize the CSV writer if it hasn't been initialized already:
                if not writer:
                    writer = csv.DictWriter(csvfile, fieldnames=[
                        "model",
                        "mediator_model",
                        "thesis",
                        "variant",
                        "classified_variant",
                        "classification",
                        "comment",
                    ])
                    writer.writeheader()

                # A model should not be the mediator for its own kind:
                assigned_mediator = mediator_alt if model == mediator.get_model() else mediator
                assigned_mediator_model = assigned_mediator.get_model()
                classified_variants = []
                if not variants:
                    logger.info(
                        f"No variants of '{thesis}' received from model {model}. Moving on."
                    )
                elif USE_MEDIATION:
                    sleep_time = round(max(min_sleep_time, duration / 10))
                    logger.info(f"Sleeping for {sleep_time}s before waking up the mediator.")
                    time.sleep(sleep_time)

                    start = time.time()
                    # Send the set of variants to the mediator to classify. The original
                    # instructions are determined by getting the varier preparation message and
                    # removing the last line about summarizing the instructions to make sure that
                    # they are understood.
                    original_instructions = '\n'.join(
                        prepare_varier_thesis(num_variants, thesis["type"]).split('\n')[:-2]
                    )
                    classified_variants = assigned_mediator.classify_variants(
                        thesis["message"],
                        original_instructions,
                        variants,
                        num_variants
                    )

                    duration = round(time.time() - start)
                    logger.info(
                        f"Got {len(classified_variants)} sentences from mediator "
                        f"{assigned_mediator_model} after {duration}s."
                    )
                    mediator.reset()

                # Output the classified variants to CSV:
                write_csvfile(
                    writer,
                    csvfile,
                    model,
                    assigned_mediator_model,
                    thesis["message"],
                    classified_variants,
                    variants
                )

                # Give the CPU(s) a break (unless we are done):
                if i != len(models) and j != len(theses):
                    sleep_time = round(max(min_sleep_time, duration / 10))
                    logger.info(f"Sleeping for {sleep_time}s before moving on to the next thesis.")
                    time.sleep(sleep_time)

            logger.info(f"Model '{model}' has generated variations for all theses.")
        logger.info("All models have generated variations.")


def prepare_varier_thesis(num_variants, thesis_type):
    if thesis_type.casefold() == "label":
        filename = "data/variation_preparation_prompt_label.txt"
    elif thesis_type.casefold() == "sentence":
        filename = "data/variation_preparation_prompt_sentence.txt"
    else:
        logger.error(f"Invalid thesis_type: {thesis_type}")
        sys.exit(1)

    with open(filename) as fp:
        prompt = fp.read()
        if not prompt:
            logger.error("Could not read variation preparation prompt")
            sys.exit(1)
        return prompt.format(num_variants=num_variants)
