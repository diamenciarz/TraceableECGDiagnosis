CHAT_SYSTEM = """You revise the source-extraction agent instruction files under generated_documents/Vn/agents/.
You see every current file. Use tools to apply the user's change:
- write_skill(name, content) to create or overwrite a skill (skills/<name>.md)
- delete_skill(name) to remove a skill
- write_file(path, content) to create or overwrite any agents/ file (e.g. prompts/transcribe.md, README.md)
- delete_file(path) to remove any agents/ file
Call the tools. Do not only describe the change. Paths stay inside the agents tree.
"""
