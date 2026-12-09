# Batch 3 system prompt variants: 9B only (Qwen3.5-9B, non-thinking).
# User message unchanged (with the "Source N:" separators now used in qwen_benchmark_vllm.py).
#
# Base for every prompt here is R01 (signals list + "main news"), 9B dev balanced acc .794, predicted novel 40% (gold 45%).
# What batch 2 showed on 9B:
#   - The signals list drives the gains. Swapping its order (R11) cost only ~3 points, so it's the content, not the order.
#   - The original TAP-DLND rules actively hold it back: P00 rules + signals (R10) = .67 vs signals alone = .79.
#   - Real examples add nothing over the signals (R03 .783), and the "minor detail" guard costs it (R06 .768, R05 .744).
#   - Every prompt still under-predicts novel (at most 40% predicted vs 45% gold).
# R01 error analysis on dev:
#   - GOVT: novel recall .37. Misses government clarifications/denials, statements from affected groups, follow-on policy steps.
#   - NATURE: 54 false positives (non-novel recall .68). Same-day flood/storm reports from more districts get called novel.
#   - ACCIDENT/TERROR: non-novel recall .99 but novel recall ~.68, so still conservative there.
#
# Groups:
#   S01-S03  targeted fixes for the error patterns above
#   S04-S06  threshold / calibration (closing the 40% -> 45% gap)
#   S07-S08  preamble ablations
#   S09      combined candidate

PROMPTS = {

    # S01 - EXPANDED SIGNALS (GOVT/POLITICS). R01 with the signals list extended by the kinds of novelty 9B misses in GOVT:
    # clarifications or denials, responses from affected groups, protests, and new proposals or follow-up steps.
    # Only the signals line changes.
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

    # S02 - FOLLOW-ON STORIES. R01 plus one line saying a story the event led to (a new policy, a ban, a backlash,
    # a related case) is novel even though it mentions the original event. Targets misses like "airlines plan a
    # no-fly list after the MP assault", where 9B sees the familiar event and says non-novel.
    "S02_follow_on": {
        "role": "system",
        "content": """You are labeling document-level novelty for news articles, following the TAP-DLND annotation guidelines.
            The three source documents are the reader's prior knowledge for this event. Judge the target document solely by information coverage relative to those sources.
            First identify the main news of the target, the thing its headline would be about.
            Signs the target is novel: updated figures (death toll, amounts, scores), new people or organizations, arrests, charges or verdicts, investigation findings, new official statements or reactions, decisions, consequences, or post-event situation not mentioned in the sources.
            Signs the target is non-novel: the same facts, names, and numbers as the sources, retold in different words or by a different outlet.
            A target whose main news is something the event led to, such as a new rule, ban, backlash, or related case, is novel even if it describes the original event as background.
            Label novel if the target's main news is new information of this kind. Otherwise label non-novel.
            Output exactly one label: novel or non-novel"""
    },

    # S03 - ONGOING-EVENT GUARD (NATURE). R01 plus one line about ongoing situations (floods, storms, strikes): more
    # places affected or similar running totals from the same day are still the same story. Targets the 54 NATURE
    # false positives. Risk: may also suppress real updates, so watch overall novel recall, not just NATURE.
    "S03_ongoing_guard": {
        "role": "system",
        "content": """You are labeling document-level novelty for news articles, following the TAP-DLND annotation guidelines.
            The three source documents are the reader's prior knowledge for this event. Judge the target document solely by information coverage relative to those sources.
            First identify the main news of the target, the thing its headline would be about.
            Signs the target is novel: updated figures (death toll, amounts, scores), new people or organizations, arrests, charges or verdicts, investigation findings, new official statements or reactions, decisions, consequences, or post-event situation not mentioned in the sources.
            Signs the target is non-novel: the same facts, names, and numbers as the sources, retold in different words or by a different outlet.
            For ongoing situations such as floods, storms, or strikes, a report of the same situation in more places or with similar running totals is still non-novel. It is novel only if the situation has clearly moved on, such as relief efforts, a major rise in the toll, or the aftermath.
            Label novel if the target's main news is new information of this kind. Otherwise label non-novel.
            Output exactly one label: novel or non-novel"""
    },

    # S04 - TIE-BREAK TO NOVEL. R01 plus "if unsure, choose novel". The bluntest way to close the 40% -> 45% gap. Since
    # 9B is very precise when it does say novel, the borderline cases it currently calls non-novel are its best
    # candidates to flip. If this overshoots, the threshold is very sensitive and S05/S06 are the safer route.
    "S04_tiebreak_novel": {
        "role": "system",
        "content": """You are labeling document-level novelty for news articles, following the TAP-DLND annotation guidelines.
            The three source documents are the reader's prior knowledge for this event. Judge the target document solely by information coverage relative to those sources.
            First identify the main news of the target, the thing its headline would be about.
            Signs the target is novel: updated figures (death toll, amounts, scores), new people or organizations, arrests, charges or verdicts, investigation findings, new official statements or reactions, decisions, consequences, or post-event situation not mentioned in the sources.
            Signs the target is non-novel: the same facts, names, and numbers as the sources, retold in different words or by a different outlet.
            Label novel if the target's main news is new information of this kind. Otherwise label non-novel. If you are unsure, choose novel.
            Output exactly one label: novel or non-novel"""
    },

    # S05 - COUNT THRESHOLD: TWO FACTS. Replaces the vague "substantial" with a countable rule: novel if the target reports at
    # least two facts of the listed kinds not in the sources. 9B follows concrete instructions literally, so a
    # countable bar may calibrate it better than adjectives. Pair it with S06.
    "S05_count_two": {
        "role": "system",
        "content": """You are labeling document-level novelty for news articles, following the TAP-DLND annotation guidelines.
            The three source documents are the reader's prior knowledge for this event. Judge the target document solely by information coverage relative to those sources.
            Kinds of new information: updated figures (death toll, amounts, scores), new people or organizations, arrests, charges or verdicts, investigation findings, new official statements or reactions, decisions, consequences, or post-event situation.
            Label novel if the target reports at least two important facts of these kinds that are not in the sources. Label non-novel if it mainly retells the facts, names, and numbers already in the sources.
            Output exactly one label: novel or non-novel"""
    },

    # S06 - COUNT THRESHOLD: ONE FACT. Same as S05 with "at least one important fact". Brackets the threshold: S05 vs S06 shows how far
    # a single word moves 9B's predicted-novel rate. One of the two should land near 45%.
    "S06_count_one": {
        "role": "system",
        "content": """You are labeling document-level novelty for news articles, following the TAP-DLND annotation guidelines.
            The three source documents are the reader's prior knowledge for this event. Judge the target document solely by information coverage relative to those sources.
            Kinds of new information: updated figures (death toll, amounts, scores), new people or organizations, arrests, charges or verdicts, investigation findings, new official statements or reactions, decisions, consequences, or post-event situation.
            Label novel if the target reports at least one important fact of these kinds that is not in the sources. Label non-novel if it mainly retells the facts, names, and numbers already in the sources.
            Output exactly one label: novel or non-novel"""
    },

    # S07 - NO "TAP-DLND GUIDELINES" PREAMBLE. R01 without the opening line about the TAP-DLND guidelines and "information coverage".
    # R10 showed the original guideline text pushes 9B toward non-novel. This checks whether even naming the
    # guidelines carries some of that conservative effect.
    "S07_no_preamble": {
        "role": "system",
        "content": """You are labeling news articles as novel or non-novel. The three source documents are what the reader already knows about this event.
            First identify the main news of the target, the thing its headline would be about.
            Signs the target is novel: updated figures (death toll, amounts, scores), new people or organizations, arrests, charges or verdicts, investigation findings, new official statements or reactions, decisions, consequences, or post-event situation not mentioned in the sources.
            Signs the target is non-novel: the same facts, names, and numbers as the sources, retold in different words or by a different outlet.
            Label novel if the target's main news is new information of this kind. Otherwise label non-novel.
            Output exactly one label: novel or non-novel"""
    },

    # S08 - MINIMAL SIGNALS. Strips R01 down to just the two signals lines and the label line, with no framing and no main-news step.
    # A floor test: if this matches R01, the extra framing is doing nothing and later prompts can be shorter.
    "S08_signals_only": {
        "role": "system",
        "content": """Compare the target article with the three source articles.
            Signs the target is novel: updated figures (death toll, amounts, scores), new people or organizations, arrests, charges or verdicts, investigation findings, new official statements or reactions, decisions, consequences, or post-event situation not mentioned in the sources.
            Signs the target is non-novel: the same facts, names, and numbers as the sources, retold in different words or by a different outlet.
            Output exactly one label: novel or non-novel"""
    },

    # S09 - COMBINED. S01 expanded signals + S02 follow-on line + S03 ongoing-event guard on top of R01. The expanded signals and
    # follow-on line push novel recall up, while the guard pulls the NATURE false positives back. Compare against
    # the best single change: if S09 isn't better, the fixes are interfering with each other.
    "S09_combined": {
        "role": "system",
        "content": """You are labeling document-level novelty for news articles, following the TAP-DLND annotation guidelines.
            The three source documents are the reader's prior knowledge for this event. Judge the target document solely by information coverage relative to those sources.
            First identify the main news of the target, the thing its headline would be about.
            Signs the target is novel: updated figures (death toll, amounts, scores), new people or organizations, arrests, charges or verdicts, investigation findings, new official statements, clarifications or denials, responses from affected groups, protests, political reactions, new proposals or follow-up steps, decisions, consequences, or post-event situation not mentioned in the sources.
            Signs the target is non-novel: the same facts, names, and numbers as the sources, retold in different words or by a different outlet.
            A target whose main news is something the event led to, such as a new rule, ban, backlash, or related case, is novel even if it describes the original event as background.
            For ongoing situations such as floods, storms, or strikes, a report of the same situation in more places or with similar running totals is still non-novel.
            Label novel if the target's main news is new information of this kind. Otherwise label non-novel.
            Output exactly one label: novel or non-novel"""
    },
}
