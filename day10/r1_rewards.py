"""Day 10: r1_rewards.py - R1-Zero style rule-based reward, GRPO advantage, rejection sampling. No model needed."""
import re
from statistics import mean, pstdev

# Q1: 11,000 in total across two accounts; savings has 10,000 more. Current? (right answer: 500)
RIGHT = 500
# One group = 4 rollouts from the base model (ILLUSTRATIVE). The model was only told the tags, not how to think.
ZERO_GROUP = [
    "<think>11,000-10,000=1,000</think><answer>1000</answer>",
    "<answer>500</answer>",
    "<think>2x+10k=11k -> x=500</think><answer>500</answer>",
    "The current account has 1,000.",
]
# After cold-start SFT, R1 step 2: the model always thinks now, but sometimes mixes languages.
R1_GROUP = [
    "<think>Soit x: 2x+10k=11k, donc x=500</think><answer>500</answer>",
    "<think>Let x: 2x+10k=11k, so x=500</think><answer>500</answer>",
    "<think>11k-10k=1k</think><answer>1000</answer>",
    "<think>Let x: 2x+10k=11k, so x=550</think><answer>550</answer>",
]
FRENCH = {"soit", "donc", "alors", "est", "le", "la"}          # the target language is English
FORMAT = re.compile(r"^<think>.+</think><answer>.+</answer>$", re.S)


def fmt(o):                                     # format reward: both tags, in the right order?
    return 1.0 if FORMAT.match(o) else 0.0


def accuracy(o):                                # accuracy reward: is the number in <answer> right?
    m = re.search(r"<answer>\s*([\d,]+)\s*</answer>", o)
    return 1.0 if m and int(m.group(1).replace(",", "")) == RIGHT else 0.0


def language(o):                                # language reward: share of thinking words that are English
    think = re.search(r"<think>(.*)</think>", o, re.S)
    words = re.findall(r"[A-Za-z]+", think.group(1)) if think else []
    return 1 - sum(w.lower() in FRENCH for w in words) / len(words) if words else 0.0


def grpo(rewards):                              # GRPO from Day 4: compare within the group
    mu, sd = mean(rewards), pstdev(rewards)
    return [(r - mu) / sd if sd else 0.0 for r in rewards]


def show(title, group, use_lang):
    print(title)
    rewards = [fmt(o) + accuracy(o) + (language(o) if use_lang else 0) for o in group]
    for i, (o, r, a) in enumerate(zip(group, rewards, grpo(rewards)), 1):
        lang = f" lang {language(o):.2f}" if use_lang else ""
        print(f"  o{i}: format {fmt(o):.0f} acc {accuracy(o):.0f}{lang}  reward {r:.2f}  adv {a:+.2f}  {o}")
    print(f"  mean {mean(rewards):.2f}  std {pstdev(rewards):.2f}\n")


show("R1-Zero (RL only): reward = format + accuracy", ZERO_GROUP, use_lang=False)
show("R1 step 2 (RL after cold-start SFT): + language reward", R1_GROUP, use_lang=True)
keep = [o for o in R1_GROUP if fmt(o) and accuracy(o) and language(o) == 1.0]
print(f"R1 step 3, rejection sampling: {len(keep)} of {len(R1_GROUP)} kept -> SFT data: {keep}")
print("Note: no weights change here. Real GRPO makes tokens with a positive advantage more likely.")
