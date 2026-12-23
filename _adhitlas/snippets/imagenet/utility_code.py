from collections import namedtuple
from typing import Union
import json
import re

import openai
import backoff
from utils import random_id

# Initialize the OpenAI client
client = openai.OpenAI()

# Named tuple for holding task information
Info = namedtuple("Info", ["name", "author", "content", "iteration_idx"])

# Format instructions for LLM response
FORMAT_INST = (
    lambda request_keys: f"Reply EXACTLY with the following JSON format.\n{str(request_keys)}\nDO NOT MISS ANY FIELDS AND MAKE SURE THE JSON FORMAT IS CORRECT!\n"
)

# Description of the role for the LLM
ROLE_DESC = lambda role: f"You are a {role}."


# Image placeholder in the task text, e.g. "<image:0427>". The image itself is never in the text.
IMAGE_PLACEHOLDER = re.compile(r"<image:\d+>")


def attach_images(msg: str):
    """
    Turns the user message into multimodal content: the text is kept as is, and right after
    the first occurrence of each image placeholder (e.g. <image:0427>) the image itself is attached.
    Every LLMAgentBase call goes through this, so ANY agent that receives taskInfo (or any text
    containing the placeholder) sees the image. Each image is attached at most once per call,
    even if the placeholder appears several times (e.g. quoted in another agent's output).
    A message without a placeholder is sent as plain text.
    """
    ...


@backoff.on_exception(backoff.expo, openai.RateLimitError)
def get_json_response_from_gpt(msg, model, system_message):
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_message},
            {"role": "user", "content": attach_images(msg)},
        ],
        reasoning_effort="[EVAL_REASONING_EFFORT]",
        max_completion_tokens=[MAX_COMPLETION_TOKENS],
        response_format={"type": "json_object"},
    )
    content = response.choices[0].message.content
    json_dict = json.loads(content)
    return json_dict


class LLMAgentBase:
    """
    Base class for an LLM agent.

    Attributes:
    - output_fields (list): Fields expected in the output.
    - agent_name (str): Name of the agent.
    - role (str): Role description for the agent.
    - model (str): Model to be used. (option. Keep it default.)
    - id (str): Unique identifier for the agent instance.
    """

    def __init__(
        self, output_fields: list, agent_name: str, role="helpful assistant", model=None
    ) -> None:
        self.output_fields = output_fields
        self.agent_name = agent_name
        self.role = role
        self.model = model if model is not None else "[EVAL_MODEL]"
        self.id = random_id()

    def generate_prompt(self, input_infos, instruction) -> tuple[str, str]:
        """
        Generates a prompt for the LLM.

        An example of a generated prompt:
        ""
        You are a helpful assistant.

        # Output Format:
        Reply EXACTLY with the following JSON format.
        ...

        # Your Task:
        Image:
          Picture: <image:0427> (...)
          Candidate classes: ...

        ### thinking #1 by Chain-of-Thought Agent hkFo (yourself):
        ...

        # Instruction:
        Please think step by step and then decide which of the 16 categories the image belongs to.
        ""
        """
        output_fields_and_description = {
            key: (
                f"Your {key}."
                if not "answer" in key
                else f"Your {key}. [ANSWER_FORMAT]"
            )
            for key in self.output_fields
        }
        system_prompt = (
            ROLE_DESC(self.role) + "\n\n" + FORMAT_INST(output_fields_and_description)
        )

        input_infos_text = ""
        for input_info in input_infos:
            if isinstance(input_info, Info):
                field_name, author, content, iteration_idx = input_info
            else:
                continue
            if author == self.__repr__():
                author += " (yourself)"
            if field_name == "task":
                input_infos_text += f"# Your Task:\n{content}\n\n"
            elif iteration_idx != -1:
                input_infos_text += (
                    f"### {field_name} #{iteration_idx+1} by {author}:\n{content}\n\n"
                )
            else:
                input_infos_text += f"### {field_name} by {author}:\n{content}\n\n"

        prompt = input_infos_text + instruction
        return system_prompt, prompt

    def query(self, input_infos: list, instruction, iteration_idx=-1) -> list[Info]:
        system_prompt, prompt = self.generate_prompt(input_infos, instruction)
        response_json = get_json_response_from_gpt(prompt, self.model, system_prompt)

        output_infos = []
        for key, value in response_json.items():
            info = Info(key, self.__repr__(), value, iteration_idx)
            output_infos.append(info)
        return output_infos

    def __repr__(self):
        return f"{self.agent_name} {self.id}"

    def __call__(self, input_infos: list, instruction, iteration_idx=-1):
        # Note:
        # The output of the LLM is a list of Info. If you are only querying one output, you should access it with [0].
        # It is a good practice to always include 'thinking' in the output.
        return self.query(input_infos, instruction, iteration_idx=iteration_idx)


[HITL_BEGIN]
class HumanExpert:
    """
[HUMAN_EXPERT_DOC]
    """

    def ask(self, taskInfo) -> str:
        ...  # [HUMAN_ASK_NOTE]

    def __call__(self, taskInfo) -> str:
        return self.ask(taskInfo)


# Provided in scope. Usage:  label = ask_human(taskInfo)   # class name (str), counted
ask_human = HumanExpert()

[SCORE_SCOPE_CONST][HUMAN_MULTI_API]


[HITL_END]
class AgentArchitecture:
    """
    Fill in your code here.
    """

    def forward(self, taskInfo) -> Union[Info, str]:
        """
        Placeholder method for processing task information.

        Args:
        - taskInfo (Info): Task information.

        Returns:
        - Answer (Union[Info, str]): Your FINAL Answer. Return either a namedtuple Info or a string of answers.
          The answer should be one of the 16 class names (lowercase), as listed in the task.
        """
        pass
