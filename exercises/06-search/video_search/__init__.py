"""Exercise 6: a small video search and summarization service over store video, with an MCP server.

It mirrors NVIDIA's Video Search and Summarization (VSS) blueprint at lab scale:

    store video -> 60 s chunks -> people blurred where the footage is real (PeopleNet)
      -> people counts per chunk (the CV metadata) -> a caption per chunk (a hosted NVIDIA VLM)
      -> an embedding per caption -> SQLite
      -> MCP tools: search_video, records_at, describe_index
      -> an agent (hosted NVIDIA Nemotron) that answers with Evidence and record ids

Every chunk is written as an OISS Evidence record, restricted, so the clips an agent cites are
the same evidence any other OISS consumer would see, under the same access roles.
"""
