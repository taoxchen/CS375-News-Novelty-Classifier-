# System prompt variants for TAP-DLND novelty classification (Qwen3.5 4B / 9B, non-thinking).
# Each entry is a drop-in replacement for the system message. The user message stays:
#   {"role": "user", "content": f"Sources {source_in}. Target: {target}"}
# Output label set is always: novel / non-novel.
#
# Groups:
#   P00        control (current prompt)
#   P01-P04    threshold / bias probes (main lever for 9B being too conservative)
#   P05-P10    zero-shot framing probes (what definition of "novel" the model responds to)
#   P11-P12    format probes (label order, minimal prompt)
#   P13-P16    few-shot (synthetic and real train-split examples, condensed)
#   P17        combined candidate (best guesses stacked together)

PROMPTS = {

    # P00 - CONTROL. Your current prompt, unchanged. Baseline: 4B ~0.76 balanced acc, 9B too conservative.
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

    # P01 - ABLATION: drop rule 3. Rule 3 ("same event alone is not enough") is an explicit push toward
    # non-novel, and combined with "minimum or no information overlap" in rule 2 it may be what makes 9B
    # over-conservative (9B follows instructions more literally). Only change vs P00 is removing rule 3.
    "P01_no_rule3": {
        "role": "system",
        "content": """You are labeling document-level novelty for news articles, following the TAP-DLND annotation guidelines.
            The three source documents are the reader's prior knowledge for this event. Judge the target document solely by information coverage relative to those sources.
            Labeling rules:
            1. Label non-novel if the target's semantic content significantly overlaps with the source documents. Different wording, compression, or another outlet retelling the same facts is still non-novel.
            2. Label novel if the target's semantic content as well as intent (direction of reporting) significantly differs from the source documents (minimum or no information overlap). It may be an update on the same event or describe a post-event situation with substantial new information.
            Output exactly one label: novel or non-novel"""
    },

    # P02 - SOFTEN RULE 2. Removes "(minimum or no information overlap)". Novel targets in this dataset are
    # follow-up reports that almost always repeat background from the sources, so "no overlap" is an
    # unrealistically high bar. Keeps rule 3 so this isolates the effect of the rule-2 wording.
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

    # P03 - BACKGROUND IS ALLOWED. P00 plus one sentence telling the model that recapped background is
    # expected in novel articles and should be ignored. Directly targets the failure mode "target
    # mentions the same event, so it overlaps, so non-novel".
    "P03_ignore_background": {
        "role": "system",
        "content": """You are labeling document-level novelty for news articles, following the TAP-DLND annotation guidelines.
            The three source documents are the reader's prior knowledge for this event. Judge the target document solely by information coverage relative to those sources.
            Labeling rules:
            1. Label non-novel if the target's semantic content significantly overlaps with the source documents. Different wording, compression, or another outlet retelling the same facts is still non-novel.
            2. Label novel if the target's semantic content as well as intent (direction of reporting) significantly differs from the source documents. It may be an update on the same event or describe a post-event situation with substantial new information.
            3. Same event alone is not enough for novel; there must be substantial new information or a clearly different reporting direction.
            Note: news updates usually recap the original event in a sentence or two. Ignore that recap and judge only whether the rest of the target is new.
            Output exactly one label: novel or non-novel"""
    },

    # P04 - BASE RATE. P00 plus a statement that the classes are roughly balanced and both errors cost the
    # same. Tests whether 9B's conservatism is a prior/calibration issue rather than a definition issue.
    "P04_base_rate": {
        "role": "system",
        "content": """You are labeling document-level novelty for news articles, following the TAP-DLND annotation guidelines.
            The three source documents are the reader's prior knowledge for this event. Judge the target document solely by information coverage relative to those sources.
            Labeling rules:
            1. Label non-novel if the target's semantic content significantly overlaps with the source documents. Different wording, compression, or another outlet retelling the same facts is still non-novel.
            2. Label novel if the target's semantic content as well as intent (direction of reporting) significantly differs from the source documents (minimum or no information overlap). It may be an update on the same event or describe a post-event situation with substantial new information.
            3. Same event alone is not enough for novel; there must be substantial new information or a clearly different reporting direction.
            About half of all targets are novel. Mislabeling a novel article as non-novel is as bad as the reverse.
            Output exactly one label: novel or non-novel"""
    },

    # P05 - READER FRAMING. Swap the rule list for a single question from the paper's framing
    # ("sources = memory of the reader"). Tests whether a simple intuitive question beats rule following.
    "P05_reader_question": {
        "role": "system",
        "content": """You are labeling document-level novelty for news articles, following the TAP-DLND annotation guidelines.
            The three source documents are everything a reader already knows about this event.
            Ask yourself: if this reader now reads the target, would they learn substantial new information about the event?
            If yes, label novel. If the target mostly tells them what they already know, even in different words, label non-novel.
            Output exactly one label: novel or non-novel"""
    },

    # P06 - TEMPORAL FRAMING. The paper says novel targets were mostly published on later dates
    # (updates) and non-novel ones were same-day reports by other outlets. Frames the task as
    # "later development vs. same-day retelling", which the model may be able to judge more easily than "overlap".
    "P06_temporal": {
        "role": "system",
        "content": """You are labeling document-level novelty for news articles, following the TAP-DLND annotation guidelines.
            The three source documents are the first reports of a news event. Judge whether the target document is a later development or a retelling of those first reports.
            Labeling rules:
            1. Label non-novel if the target reads like another outlet's report of the same initial facts found in the sources, even if worded differently.
            2. Label novel if the target reports what happened next: an update, new developments, investigation, reactions, consequences, or the post-event situation, with substantial information not in the sources.
            Output exactly one label: novel or non-novel"""
    },

    # P07 - NOVELTY SIGNALS CHECKLIST. The paper's strongest feature was "new word count" (new entities,
    # numbers, concepts). Gives the model concrete things to look for instead of the abstract "semantic content".
    "P07_novel_signals": {
        "role": "system",
        "content": """You are labeling document-level novelty for news articles, following the TAP-DLND annotation guidelines.
            The three source documents are the reader's prior knowledge for this event. Judge the target document solely by information coverage relative to those sources.
            Signs the target is novel: updated figures (death toll, amounts, scores), new people or organizations, arrests, charges or verdicts, investigation findings, new official statements or reactions, decisions, consequences, or post-event situation not mentioned in the sources.
            Signs the target is non-novel: the same facts, names, and numbers as the sources, retold in different words or by a different outlet.
            Label novel if the target contains substantial new information of this kind. Otherwise label non-novel.
            Output exactly one label: novel or non-novel"""
    },

    # P08 - NARROW NON-NOVEL (lean novel). Flip which class needs justification: non-novel only when nearly
    # everything is already covered. Expected to raise novel recall; aimed at 9B. May over-call on 4B.
    "P08_narrow_nonnovel": {
        "role": "system",
        "content": """You are labeling document-level novelty for news articles, following the TAP-DLND annotation guidelines.
            The three source documents are the reader's prior knowledge for this event. Judge the target document solely by information coverage relative to those sources.
            Labeling rules:
            1. Label non-novel only if nearly all of the target's facts are already stated in the sources, possibly in different words or by a different outlet.
            2. Otherwise, if the target adds substantial facts, developments, or a different angle on the event, label novel.
            Output exactly one label: novel or non-novel"""
    },

    # P09 - NARROW NOVEL (lean non-novel). Mirror of P08, used as a bracket. If 4B improves here, 4B is
    # over-calling novel; if 9B gets even worse, it confirms the threshold is the lever.
    "P09_narrow_novel": {
        "role": "system",
        "content": """You are labeling document-level novelty for news articles, following the TAP-DLND annotation guidelines.
            The three source documents are the reader's prior knowledge for this event. Judge the target document solely by information coverage relative to those sources.
            Labeling rules:
            1. Label novel only if most of the target's content is information not found in the sources, such as a clear update or post-event development.
            2. Otherwise, if the target's main facts are already covered by the sources, label non-novel.
            Output exactly one label: novel or non-novel"""
    },

    # P10 - MAIN POINT / INTENT. Operationalizes the paper's "intent (direction of reporting)" by asking the
    # model to judge only the target's headline-level news. Long articles that recap a lot but lead with
    # a new development should come out novel.
    "P10_main_point": {
        "role": "system",
        "content": """You are labeling document-level novelty for news articles, following the TAP-DLND annotation guidelines.
            The three source documents are the reader's prior knowledge for this event.
            Identify the main news of the target document, the thing its headline would be about.
            Label non-novel if that main news is already reported in the sources.
            Label novel if the main news is a development, angle, or set of facts the sources do not report.
            Output exactly one label: novel or non-novel"""
    },

    # P11 - LABEL ORDER. P00 with the labels listed as "non-novel or novel" (and non-novel rule kept first).
    # Small models can have a first-token / recency bias toward one label. Only the final line changes.
    "P11_label_order": {
        "role": "system",
        "content": """You are labeling document-level novelty for news articles, following the TAP-DLND annotation guidelines.
            The three source documents are the reader's prior knowledge for this event. Judge the target document solely by information coverage relative to those sources.
            Labeling rules:
            1. Label non-novel if the target's semantic content significantly overlaps with the source documents. Different wording, compression, or another outlet retelling the same facts is still non-novel.
            2. Label novel if the target's semantic content as well as intent (direction of reporting) significantly differs from the source documents (minimum or no information overlap). It may be an update on the same event or describe a post-event situation with substantial new information.
            3. Same event alone is not enough for novel; there must be substantial new information or a clearly different reporting direction.
            Output exactly one label: non-novel or novel"""
    },

    # P12 - MINIMAL. Short prompt with only the core definition, no rules list. Tests whether the extra
    # instructions in P00 help or just add pressure (9B may over-weight every caveat).
    "P12_minimal": {
        "role": "system",
        "content": """You are labeling document-level novelty for news articles. The three source documents are what the reader already knows about this event.
            Label the target novel if it contains substantial new information relative to the sources, and non-novel if its content is mostly already covered by the sources.
            Output exactly one label: novel or non-novel"""
    },

    # P13 - SYNTHETIC 2-SHOT. P00 plus one short invented example per class on a generic event
    # (same event in both, so the only difference is new info vs retelling).
    "P13_fewshot_synthetic_2": {
        "role": "system",
        "content": """You are labeling document-level novelty for news articles, following the TAP-DLND annotation guidelines.
            The three source documents are the reader's prior knowledge for this event. Judge the target document solely by information coverage relative to those sources.
            Labeling rules:
            1. Label non-novel if the target's semantic content significantly overlaps with the source documents. Different wording, compression, or another outlet retelling the same facts is still non-novel.
            2. Label novel if the target's semantic content as well as intent (direction of reporting) significantly differs from the source documents. It may be an update on the same event or describe a post-event situation with substantial new information.
            3. Same event alone is not enough for novel; there must be substantial new information or a clearly different reporting direction.

            Example sources: A fire broke out at a textile factory in Surat on Monday night, killing 6 workers. Firefighters took four hours to control the blaze. The cause is not yet known.
            Example target: Six workers died after a blaze tore through a Surat textile unit late Monday. It took fire crews around four hours to bring it under control, and officials have not determined the cause.
            Label: non-novel

            Example sources: (same as above)
            Example target: Police arrested the owner of the Surat textile factory on Wednesday after an inquiry found the building had no fire clearance. The death toll rose to 9, and the state announced Rs 4 lakh compensation for each victim's family.
            Label: novel

            Output exactly one label: novel or non-novel"""
    },

    # P14 - SYNTHETIC 4-SHOT, HARD CASES. Covers the confusing cases: paraphrase (non-novel), updated
    # numbers (novel), same event but new angle such as reactions or consequences (novel), and a retelling
    # with one minor extra quote (non-novel). Teaches where the threshold sits.
    "P14_fewshot_synthetic_4": {
        "role": "system",
        "content": """You are labeling document-level novelty for news articles, following the TAP-DLND annotation guidelines.
            The three source documents are the reader's prior knowledge for this event. Judge the target document solely by information coverage relative to those sources.
            Label novel if the target adds substantial new information or a different direction of reporting. Label non-novel if it mostly repeats what the sources already say.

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

    # P15 - REAL 2-SHOT FROM TRAIN SPLIT (condensed). ACCE003 (Etah bus crash, gold non-novel) and ACCE007
    # (Kyrgyzstan plane crash, gold novel). The novel one heavily overlaps the sources but updates the death
    # toll (15-16 -> 32) and pilot deaths, which shows the dataset's actual (fairly liberal) threshold for novel.
    "P15_fewshot_real_2": {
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

            Output exactly one label: novel or non-novel"""
    },

    # P16 - REAL 2-SHOT + SIGNALS. P15 examples with the P07 signal list attached, so the model gets both the
    # rule ("updated figures count") and a grounded example of it. Tests whether rules and examples stack.
    "P16_fewshot_real_2_signals": {
        "role": "system",
        "content": """You are labeling document-level novelty for news articles, following the TAP-DLND annotation guidelines.
            The three source documents are the reader's prior knowledge for this event. Judge the target document solely by information coverage relative to those sources.
            Signs the target is novel: updated figures, new people or organizations, arrests or verdicts, investigation findings, new statements or reactions, consequences, or post-event situation not in the sources.
            Signs the target is non-novel: the same facts, names, and numbers as the sources, retold in different words or by a different outlet.

            Example 1 sources: At least 13 people, including 12 schoolchildren, were killed when a school bus collided head-on with a truck in Etah, Uttar Pradesh; 15 children were injured. Fifteen children were killed and 25 injured when their bus crashed into a speeding truck in Etah; PM Modi expressed grief. At least 15 children died and 30 were injured; police said the truck was speeding in dense fog.
            Example 1 target: Police say at least 15 young children were killed after a school bus collided with a truck in Etah, Uttar Pradesh. Forty other children were injured Thursday morning when the speeding truck hit the bus head-on. Low visibility from dense fog was a factor.
            Label: non-novel

            Example 2 sources: A Boeing 747 cargo plane came down in a residential area near Kyrgyzstan's Manas airport; 15 local people were killed and one pilot's body was recovered. A cargo plane from Hong Kong crashed near Bishkek, killing 16; foggy weather contributed. Turkish flight 6491 crashed at 7:31 am in the village of Dacha-Suu; at least 15 killed and 6 injured.
            Example 2 target: A cargo plane attempting to land at Kyrgyzstan's main airport in thick fog crashed in a populated area, leaving at least 32 people dead. Most of the dead are from the village of Dacha-Suu. All four pilots also died, the health ministry said.
            Label: novel

            Output exactly one label: novel or non-novel"""
    },

    # P17 - COMBINED CANDIDATE. Stacks the changes most likely to help 9B: no rule 3 (P01), no "minimum
    # overlap" (P02), ignore background recap (P03), temporal framing (P06), concrete signals (P07).
    # If this beats every single-change variant, the effects add up; if not, compare it with the best single variant.
    "P17_combined": {
        "role": "system",
        "content": """You are labeling document-level novelty for news articles, following the TAP-DLND annotation guidelines.
            The three source documents are the first reports of a news event and represent the reader's prior knowledge. Judge the target document solely by information coverage relative to those sources.
            Labeling rules:
            1. Label non-novel if the target retells the same facts as the sources, even in different words, compressed, or from another outlet.
            2. Label novel if the target adds substantial new information or a different direction of reporting: updated figures, new people, arrests or verdicts, investigation findings, reactions, consequences, or the post-event situation.
            3. Updates usually recap the original event briefly. Ignore the recap and judge whether the rest is new.
            Output exactly one label: novel or non-novel"""
    },
}
