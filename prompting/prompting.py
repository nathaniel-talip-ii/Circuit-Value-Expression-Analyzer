from openai import OpenAI
from detection.detect_meshes import mesh
import ui.settings as settings

def return_prompt_result(mesh_list: list[mesh.Mesh]) -> str:
    # check if there's llm info in the settings and block if there's none
    if not _has_llm_info():
        return "No LLM info! Please enter them in settings beforehand!"

    # block if no meshes were detected
    if len(mesh_list) <= 0:
        return "The mesh list is empty and analysis cannot proceed"

    # create the prompt
    prompt = "You are given a circuit with the following meshes, whose components are listed clockwise:\n"
    for mesh_index, mesh_member in enumerate(mesh_list):
        prompt = prompt + f"Mesh {mesh_index}:\n"
        prompt = prompt + str(mesh_member)
        if mesh_index < len(mesh_list) - 1: prompt = prompt + "\n"

    prompt = prompt + "The angles associated with each component represent their physical rotation when encountered while analyzing each mesh clockwise, do not represent any phasors, and follow the following convention: \n"
    prompt = prompt + "> On voltage sources, 0 degrees means positive above and negative below \n"
    prompt = prompt + "> On current sources, 0 degrees means it is pointing upwards \n"
    prompt = prompt + "> On all other components, 0 degrees means it is oriented vertically \n"
    prompt = prompt + "Create equations within the time domain representing the currents within each mesh within this circuit. Only give the expressions, no identification of givens, solutions, nor the equations to use. Write them as plain text, without any LaTex formatting."

    # now send to deepseek
    try:
        client = OpenAI(
            api_key=settings.SETTINGS.get_setting("LLM-specific", "api_key"),
            base_url=settings.SETTINGS.get_setting("LLM-specific", "url")
        )

        chat = client.chat.completions.create(
            model=settings.SETTINGS.get_setting("LLM-specific", "model"),
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )
        return chat.choices[0].message.content
    except Exception: return "Something went wrong in analysis. Either you mistyped the details for your API key in the settings, you're out of tokens, or you have no internet connection."

def _has_llm_info() -> bool:
    has_url = settings.SETTINGS.get_setting("LLM-specific", "url") is not None and len(settings.SETTINGS.get_setting("LLM-specific", "url")) > 0
    has_api_key = settings.SETTINGS.get_setting("LLM-specific", "api_key") is not None and len(settings.SETTINGS.get_setting("LLM-specific", "api_key")) > 0
    has_model = settings.SETTINGS.get_setting("LLM-specific", "model") is not None and len(settings.SETTINGS.get_setting("LLM-specific", "model")) > 0

    return has_url and has_api_key and has_model