# Batch 2 system prompt variants for TAP-DLND novelty classification (Qwen3.5 4B / 9B, non-thinking).
# User message unchanged:  {"role": "user", "content": f"Sources {source_in}. Target: {target}"}
#
# Batch 1 takeaways this batch builds on:
#   - 9B: only concrete "signs of novelty" lists (P07 .79, P16 .78) and real examples (P15 .73) moved it.
#     Abstract threshold wording (P01-P04, P08, P12) barely moved it.
#   - 4B: few-shot examples were best (P13/P14 .795, P15 .785). The signals list made it over-call
#     novel (P07 novel recall .98, non-novel recall .49).
#   - Order mattered a lot (P11 flipped 4B toward novel and 9B toward non-novel), so a few prompts here
#     are diagnostics that isolate order vs content.
#
# Groups:
#   R01-R02  9B track: push P07 a bit further toward novel
#   R03-R05  real 4-shot and signals, with ablations (main candidates for one prompt that works on both)
#   R06-R07  4B track: signals with a guard against over-calling novel
#   R08-R09  4B track: few-shot built on its best zero-shot framings
#   R10-R11  diagnostics: does P07 work because of its content or its ordering?
#   R12-R14  new framings

# ---------------------------------------------------------------------------------------------------
# Shared real train-split examples (condensed). Gold labels from dataset.json, no dev events used.
#   ACCE003 Etah bus crash, non-novel: same facts retold.
#   ACCE007 Kyrgyz plane crash, novel: heavy overlap, but the death toll is updated (15-16 -> 32).
#   PLTE042 Pakistan arrests Indian fishermen, non-novel: retelling with a minor extra detail.
#   PLTE042 same event, novel: next step (court sends them to jail) with a full recap of the arrest.
# The PLTE042 pair is the most informative: same event, both targets recap the arrest, and the
# label depends only on whether a new development is reported.
# ---------------------------------------------------------------------------------------------------
REAL_4 = """Example 1 sources: At least 13 people, including 12 schoolchildren, were killed when a school bus collided head-on with a truck in Etah, Uttar Pradesh; 15 children were injured. Fifteen children were killed and 25 injured when their bus crashed into a speeding truck in Etah; PM Modi expressed grief. At least 15 children died and 30 were injured; police said the truck was speeding in dense fog.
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
            Label: novel"""

PROMPTS = {

    # R01 - 9B: SIGNALS + MAIN POINT. P07 (best 9B) plus P10's "judge the headline news" instruction (second
    # best zero-shot on 9B). Both moved 9B toward novel on their own; tests whether they add up.
    "R01_signals_mainpoint": {
        "role": "system",
        "content": """You are labeling document-level novelty for news articles, following the TAP-DLND annotation guidelines.
            The three source documents are the reader's prior knowledge for this event. Judge the target document solely by information coverage relative to those sources.
            First identify the main news of the target, the thing its headline would be about.
            Signs the target is novel: updated figures (death toll, amounts, scores), new people or organizations, arrests, charges or verdicts, investigation findings, new official statements or reactions, decisions, consequences, or post-event situation not mentioned in the sources.
            Signs the target is non-novel: the same facts, names, and numbers as the sources, retold in different words or by a different outlet.
            Label novel if the target's main news is new information of this kind. Otherwise label non-novel.
            Output exactly one label: novel or non-novel"""
    },

    # R02 - 9B: SIGNALS + RECAP IS FINE. P07 plus one line saying novel articles normally recap the event.
    # 9B at P07 still predicts novel 40% of the time vs 45% gold. Its remaining misses are probably
    # updates that recap heavily, and this targets them. On its own (P03) this line helped 4B more than 9B.
    "R02_signals_recap_ok": {
        "role": "system",
        "content": """You are labeling document-level novelty for news articles, following the TAP-DLND annotation guidelines.
            The three source documents are the reader's prior knowledge for this event. Judge the target document solely by information coverage relative to those sources.
            Signs the target is novel: updated figures (death toll, amounts, scores), new people or organizations, arrests, charges or verdicts, investigation findings, new official statements or reactions, decisions, consequences, or post-event situation not mentioned in the sources.
            Signs the target is non-novel: the same facts, names, and numbers as the sources, retold in different words or by a different outlet.
            Novel articles usually also recap the original event. A recap does not make the target non-novel if it also reports new information of the kind above.
            Label novel if the target contains substantial new information of this kind. Otherwise label non-novel.
            Output exactly one label: novel or non-novel"""
    },

    # R03 - BOTH: SIGNALS + REAL 4-SHOT. P16 with two more real examples (the PLTE042 pair). On 4B, P16 over-called
    # novel. The new non-novel example (a retelling with a minor extra detail) should pull 4B back,
    # while the novel recap-plus-next-step example should keep 9B's novel recall up.
    "R03_signals_real4": {
        "role": "system",
        "content": """You are labeling document-level novelty for news articles, following the TAP-DLND annotation guidelines.
            The three source documents are the reader's prior knowledge for this event. Judge the target document solely by information coverage relative to those sources.
            Signs the target is novel: updated figures, new people or organizations, arrests or verdicts, investigation findings, new statements or reactions, consequences, or post-event situation not in the sources.
            Signs the target is non-novel: the same facts, names, and numbers as the sources, retold in different words or by a different outlet.

            """ + REAL_4 + """

            Output exactly one label: novel or non-novel"""
    },

    # R04 - BOTH: REAL 4-SHOT, NO SIGNALS. Ablation of R03 (P15 wording plus 4 examples). P15 was the most balanced
    # prompt across both models in batch 1 (4B .785, 9B .725). Tests whether more real examples alone close the 9B gap.
    "R04_real4": {
        "role": "system",
        "content": """You are labeling document-level novelty for news articles, following the TAP-DLND annotation guidelines.
            The three source documents are the reader's prior knowledge for this event. Judge the target document solely by information coverage relative to those sources.
            Label novel if the target adds substantial new information or a different direction of reporting, such as an update. Label non-novel if it mostly repeats what the sources already say.

            """ + REAL_4 + """

            Output exactly one label: novel or non-novel"""
    },

    # R05 - BOTH: SIGNALS + GUARD + REAL 4-SHOT. R03 plus the R06 guard sentence. Main candidate for a single prompt
    # that works on both models: signals and examples for 9B, the guard and the non-novel examples for 4B.
    "R05_signals_guard_real4": {
        "role": "system",
        "content": """You are labeling document-level novelty for news articles, following the TAP-DLND annotation guidelines.
            The three source documents are the reader's prior knowledge for this event. Judge the target document solely by information coverage relative to those sources.
            Signs the target is novel: updated figures, new people or organizations, arrests or verdicts, investigation findings, new statements or reactions, consequences, or post-event situation not in the sources.
            Signs the target is non-novel: the same facts, names, and numbers as the sources, retold in different words or by a different outlet.
            A single minor extra detail, such as an extra quote, background context, or a slightly different count from the same day, is not enough for novel.

            """ + REAL_4 + """

            Output exactly one label: novel or non-novel"""
    },

    # R06 - 4B: SIGNALS + GUARD. P07 plus one sentence ruling out the minor-detail case. P07 made 4B call
    # almost everything novel (novel recall .98, non-novel recall .49), likely because any new number or
    # quote matched a sign. Expect 4B to recover non-novel recall. Watch how much 9B drops from .79.
    "R06_signals_guard": {
        "role": "system",
        "content": """You are labeling document-level novelty for news articles, following the TAP-DLND annotation guidelines.
            The three source documents are the reader's prior knowledge for this event. Judge the target document solely by information coverage relative to those sources.
            Signs the target is novel: updated figures (death toll, amounts, scores), new people or organizations, arrests, charges or verdicts, investigation findings, new official statements or reactions, decisions, consequences, or post-event situation not mentioned in the sources.
            Signs the target is non-novel: the same facts, names, and numbers as the sources, retold in different words or by a different outlet.
            A single minor extra detail, such as an extra quote, background context, or a slightly different count from the same day, is not enough for novel.
            Label novel if the target contains substantial new information of this kind. Otherwise label non-novel.
            Output exactly one label: novel or non-novel"""
    },

    # R07 - 4B: SIGNALS + CONFIRMED-DETAILS HARD CASE. R06 plus a real Xiaomi pair (BUSE033, train). The
    # non-novel target adds a price and specs, but the sources had already anticipated them, so it is still
    # the same story. The novel target turns to a different announcement. Teaches 4B that new specifics
    # within the same story do not count, while a new direction does.
    "R07_signals_guard_xiaomi": {
        "role": "system",
        "content": """You are labeling document-level novelty for news articles, following the TAP-DLND annotation guidelines.
            The three source documents are the reader's prior knowledge for this event. Judge the target document solely by information coverage relative to those sources.
            Signs the target is novel: updated figures, new people or organizations, arrests or verdicts, investigation findings, new statements or reactions, decisions, consequences, or post-event situation not mentioned in the sources.
            Signs the target is non-novel: the same facts, names, and numbers as the sources, retold in different words or by a different outlet.
            A single minor extra detail, such as an extra quote, background context, or a confirmed detail the sources already expected, is not enough for novel.

            Example sources: Xiaomi will launch the Redmi 4A in India on Monday as an Amazon exclusive. It has a 5-inch HD display, Snapdragon 425 processor and 2GB RAM, and is expected to cost under Rs 6,000.
            Example target: Xiaomi has launched the Redmi 4A in India at Rs 5,999. It has a 5-inch 720p display, Snapdragon 425, 2GB RAM, 16GB storage and a 13MP camera, and will be sold on Amazon in three colors.
            Label: non-novel

            Example sources: (same as above)
            Example target: Xiaomi VP Manu Kumar Jain announced the company will soon launch successors to the Redmi 3S and Redmi 3S Prime, shortly after the Redmi 4A launch. A teaser shows the top half of the new phone.
            Label: novel

            Output exactly one label: novel or non-novel"""
    },

    # R08 - 4B: GUIDELINES + SYNTHETIC 4-SHOT. P00's rules with P14's four hard-case examples. On 4B, P13 (rules plus
    # 2 examples) leaned non-novel and P14 (light rules plus 4 examples) leaned novel, both at .795. Combining them
    # should land in between and might beat both.
    "R08_rules_synth4": {
        "role": "system",
        "content": """You are labeling document-level novelty for news articles, following the TAP-DLND annotation guidelines.
            The three source documents are the reader's prior knowledge for this event. Judge the target document solely by information coverage relative to those sources.
            Labeling rules:
            1. Label non-novel if the target's semantic content significantly overlaps with the source documents. Different wording, compression, or another outlet retelling the same facts is still non-novel.
            2. Label novel if the target's semantic content as well as intent (direction of reporting) significantly differs from the source documents. It may be an update on the same event or describe a post-event situation with substantial new information.
            3. Same event alone is not enough for novel; there must be substantial new information or a clearly different reporting direction.

            Example sources: The central bank raised its key interest rate by 0.25% to 6.5% on Wednesday, citing high inflation. The governor said further hikes are possible.
            Target A: The central bank lifted the repo rate by 25 basis points to 6.5% on Wednesday to fight inflation and did not rule out more increases.
            Label: non-novel (same facts, different wording)
            Target B: The central bank lifted the rate to 6.5% on Wednesday. Its governor said inflation remains the main concern, adding, "We will act as needed."
            Label: non-novel (one extra quote, but nothing substantial is new)
            Target C: A day after the rate hike, three major banks raised home loan rates and stock markets fell 2%, with real estate shares hit hardest.
            Label: novel (consequences not in the sources)
            Target D: Opposition parties criticized the rate hike, saying it would hurt small businesses, while industry groups demanded tax relief to offset the higher borrowing costs.
            Label: novel (different reporting direction: reactions)

            Output exactly one label: novel or non-novel"""
    },

    # R09 - 4B: TEMPORAL + REAL 4-SHOT. P06 (best zero-shot on 4B, leaned non-novel) plus the real examples (which
    # leaned novel on 4B in P15). The two biases may cancel. The examples also act out the temporal story:
    # Example 4 is literally "what happened next".
    "R09_temporal_real4": {
        "role": "system",
        "content": """You are labeling document-level novelty for news articles, following the TAP-DLND annotation guidelines.
            The three source documents are the first reports of a news event. Judge whether the target document is a later development or a retelling of those first reports.
            Labeling rules:
            1. Label non-novel if the target reads like another outlet's report of the same initial facts found in the sources, even if worded differently.
            2. Label novel if the target reports what happened next: an update, new developments, investigation, reactions, consequences, or the post-event situation, with substantial information not in the sources.

            """ + REAL_4 + """

            Output exactly one label: novel or non-novel"""
    },

    # R10 - DIAGNOSTIC: P00 GUIDELINES + SIGNALS BLOCK. Keeps P00 word for word and appends P07's two "Signs" lines.
    # P17 (signals folded into the rules) only reached .44 novel recall on 9B, while P07 (signals replacing the
    # rules) reached .72. This shows whether the signals still work alongside the original guidelines or
    # need to replace them.
    "R10_guidelines_plus_signals": {
        "role": "system",
        "content": """You are labeling document-level novelty for news articles, following the TAP-DLND annotation guidelines.
            The three source documents are the reader's prior knowledge for this event. Judge the target document solely by information coverage relative to those sources.
            Labeling rules:
            1. Label non-novel if the target's semantic content significantly overlaps with the source documents. Different wording, compression, or another outlet retelling the same facts is still non-novel.
            2. Label novel if the target's semantic content as well as intent (direction of reporting) significantly differs from the source documents (minimum or no information overlap). It may be an update on the same event or describe a post-event situation with substantial new information.
            3. Same event alone is not enough for novel; there must be substantial new information or a clearly different reporting direction.
            Signs the target is novel: updated figures (death toll, amounts, scores), new people or organizations, arrests, charges or verdicts, investigation findings, new official statements or reactions, decisions, consequences, or post-event situation not mentioned in the sources.
            Signs the target is non-novel: the same facts, names, and numbers as the sources, retold in different words or by a different outlet.
            Output exactly one label: novel or non-novel"""
    },

    # R11 - DIAGNOSTIC: P07 WITH ORDER SWAPPED. Same content as P07, but the non-novel signs come first and the decision
    # line is phrased around non-novel. P11 showed big order effects in opposite directions per model. If 9B drops
    # a lot here, P07 worked partly because of ordering (novel described first), not only its content.
    "R11_signals_order_swapped": {
        "role": "system",
        "content": """You are labeling document-level novelty for news articles, following the TAP-DLND annotation guidelines.
            The three source documents are the reader's prior knowledge for this event. Judge the target document solely by information coverage relative to those sources.
            Signs the target is non-novel: the same facts, names, and numbers as the sources, retold in different words or by a different outlet.
            Signs the target is novel: updated figures (death toll, amounts, scores), new people or organizations, arrests, charges or verdicts, investigation findings, new official statements or reactions, decisions, consequences, or post-event situation not mentioned in the sources.
            Label non-novel if the target mostly retells the sources. Otherwise, if it contains substantial new information of the kind above, label novel.
            Output exactly one label: novel or non-novel"""
    },

    # R12 - NEW FRAMING: NOVEL RULE FIRST. P00 with rules 1 and 2 swapped and nothing else changed. A cheap check on
    # whether 9B simply favors whichever class is defined first. Pair it with R11.
    "R12_rules_novel_first": {
        "role": "system",
        "content": """You are labeling document-level novelty for news articles, following the TAP-DLND annotation guidelines.
            The three source documents are the reader's prior knowledge for this event. Judge the target document solely by information coverage relative to those sources.
            Labeling rules:
            1. Label novel if the target's semantic content as well as intent (direction of reporting) significantly differs from the source documents (minimum or no information overlap). It may be an update on the same event or describe a post-event situation with substantial new information.
            2. Label non-novel if the target's semantic content significantly overlaps with the source documents. Different wording, compression, or another outlet retelling the same facts is still non-novel.
            3. Same event alone is not enough for novel; there must be substantial new information or a clearly different reporting direction.
            Output exactly one label: novel or non-novel"""
    },

    # R13 - NEW FRAMING: EDITOR / DUPLICATE. Recasts the task as a concrete editorial decision: run the target as a new
    # story, or drop it as a duplicate. "Duplicate" is a narrow, concrete concept, which may stop 9B from
    # treating "same event" as "same content". Different style from all batch 1 prompts.
    "R13_editor_duplicate": {
        "role": "system",
        "content": """You are a news editor. Your readers have already read the three source articles about this event.
            Decide whether the target article is worth running as a new story for them, or should be dropped as a duplicate.
            Drop it as a duplicate (non-novel) if it reports the same facts as the sources, even rewritten, shortened, or from a different outlet.
            Run it as new (novel) if it brings readers a development they have not seen: updated figures, arrests or verdicts, investigation findings, reactions, decisions, consequences, or the aftermath.
            Output exactly one label: novel or non-novel"""
    },

    # R14 - NEW FRAMING: TEMPORAL + SIGNALS. P06's temporal framing (best zero-shot on 4B) merged with P07's signals list (best
    # on 9B). The signals become the concrete content of "what happened next", so the list reads as follow-up
    # events rather than any new detail. That may avoid 4B's over-calling while keeping 9B's gain.
    "R14_temporal_signals": {
        "role": "system",
        "content": """You are labeling document-level novelty for news articles, following the TAP-DLND annotation guidelines.
            The three source documents are the first reports of a news event. Judge whether the target document is a later development or a retelling of those first reports.
            Signs of a later development (novel): updated figures, arrests, charges or verdicts, investigation findings, new official statements or reactions, decisions, consequences, or the post-event situation.
            Signs of a retelling (non-novel): the same initial facts, names, and numbers as the sources, reported by a different outlet or in different words.
            Output exactly one label: novel or non-novel"""
    },
}
