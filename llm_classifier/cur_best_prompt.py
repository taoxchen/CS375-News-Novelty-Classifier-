PROMPTS = {
    # more explict signs that the article is novel.
    "S01_signals_expanded": {
        "role": "system",
        "content": """You are labeling document-level novelty for news articles, following the TAP-DLND annotation guidelines.
            The three source documents are the reader's prior knowledge for this event. Judge the target document solely by information coverage relative to those sources.
            First identify the main news of the target, the thing its headline would be about.
            Signs the target is novel: updated figures (death toll, amounts, scores), new people or organizations, arrests, charges or verdicts, investigation findings, new official statements, clarifications or denials, responses from affected groups, protests, political reactions, new proposals or follow-up steps, decisions, consequences, or post-event situation not mentioned in the sources.
            Signs the target is non-novel: the same facts, names, and numbers as the sources, retold in different words or by a different outlet.
            Label novel if the target's main news is new information of this kind. Otherwise label non-novel.
            Output exactly one label: novel or non-novel"""
    },

}
