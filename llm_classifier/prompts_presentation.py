
PROMPTS = {
    #first prompt, based on the exact wording of the paper
    "P00_control": {
        "role": "system",
        "content": """You are labeling document-level novelty for news articles, following the TAP-DLND annotation guidelines.
            The three source documents are the reader's prior knowledge for this event. Judge the target document solely by information coverage relative to those sources.
            Labeling rules:
            1. Label non-novel if the target's semantic content significantly overlaps with the source documents. Different wording, compression, or another outlet retelling the same facts is still non-novel.
            2. Label novel if the target's semantic content as well as intent (direction of reporting) significantly differs from the source documents (minimum or no information overlap). It may be an update on the same event or describe a post-event situation with substantial new information.
            3. Same event alone is not enough for novel; there must be substantial new information or a clearly different reporting direction.
            Output exactly one label: novel or non-novel"""
    },

    # reduce restriction on information overlap
    "P02_soft_rule2": {
        "role": "system",
        "content": """You are labeling document-level novelty for news articles, following the TAP-DLND annotation guidelines.
            The three source documents are the reader's prior knowledge for this event. Judge the target document solely by information coverage relative to those sources.
            Labeling rules:
            1. Label non-novel if the target's semantic content significantly overlaps with the source documents. Different wording, compression, or another outlet retelling the same facts is still non-novel.
            2. Label novel if the target adds substantial new information or takes a different direction of reporting than the sources. It may be an update on the same event or describe a post-event situation. Repeating some background from the sources does not make it non-novel.
            3. Same event alone is not enough for novel; there must be substantial new information or a clearly different reporting direction.
            Output exactly one label: novel or non-novel"""
    },

    # few shot, 4 real examples from train
    "R04_real4": {
        "role": "system",
        "content": """You are labeling document-level novelty for news articles, following the TAP-DLND annotation guidelines.
            The three source documents are the reader's prior knowledge for this event. Judge the target document solely by information coverage relative to those sources.
            Label novel if the target adds substantial new information or a different direction of reporting, such as an update. Label non-novel if it mostly repeats what the sources already say.

            Example 1 sources: At least 13 people, including 12 schoolchildren, were killed when a school bus collided head-on with a truck in Etah, Uttar Pradesh; 15 children were injured. Fifteen children were killed and 25 injured when their bus crashed into a speeding truck in Etah; PM Modi expressed grief. At least 15 children died and 30 were injured; police said the truck was speeding in dense fog.
            Example 1 target: Police say at least 15 young children were killed after a school bus collided with a truck in Etah, Uttar Pradesh. Forty other children were injured Thursday morning when the speeding truck hit the bus head-on. Low visibility from dense fog was a factor.
            Label: non-novel

            Example 2 sources: A Boeing 747 cargo plane came down in a residential area near Kyrgyzstan's Manas airport; 15 local people were killed and one pilot's body was recovered. A cargo plane from Hong Kong crashed near Bishkek, killing 16; foggy weather contributed. Turkish flight 6491 crashed at 7:31 am in the village of Dacha-Suu; at least 15 killed and 6 injured.
            Example 2 target: A cargo plane attempting to land at Kyrgyzstan's main airport in thick fog crashed in a populated area, leaving at least 32 people dead. Most of the dead are from the village of Dacha-Suu. All four pilots also died, the health ministry said.
            Label: novel

            Example 3 sources: Pakistan's Maritime Security Agency arrested at least 100 Indian fishermen for illegally fishing in its waters on Saturday night and impounded 19 wooden boats. A police official said the men would be taken to court on Monday. (All three sources report these same facts.)
            Example 3 target: The Maritime Security Agency arrested more than 100 Indian fishermen for fishing in Pakistani waters, Waqt News reported. Police said the agency handed over the fishermen and their boats. It was the biggest catch of Indian fishermen in recent months, and many fishermen from both countries remain in each other's jails.
            Label: non-novel

            Example 4 sources: (same as Example 3)
            Example 4 target: A civil judge in Karachi on Monday sent 104 Indian fishermen to jail after they were presented by police. The fishermen were arrested on Saturday by the Maritime Security Agency for illegally fishing in Pakistani waters, and 19 boats were seized. Security along the maritime border has since been tightened.
            Label: novel

            Output exactly one label: novel or non-novel"""
    },

    #explicitly explain signs and things that make an aritcle novel
    "P07_novel_signals": {
        "role": "system",
        "content": """You are labeling document-level novelty for news articles, following the TAP-DLND annotation guidelines.
            The three source documents are the reader's prior knowledge for this event. Judge the target document solely by information coverage relative to those sources.
            Signs the target is novel: updated figures (death toll, amounts, scores), new people or organizations, arrests, charges or verdicts, investigation findings, new official statements or reactions, decisions, consequences, or post-event situation not mentioned in the sources.
            Signs the target is non-novel: the same facts, names, and numbers as the sources, retold in different words or by a different outlet.
            Label novel if the target contains substantial new information of this kind. Otherwise label non-novel.
            Output exactly one label: novel or non-novel"""
    },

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
