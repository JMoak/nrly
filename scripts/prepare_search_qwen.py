"""Write a reproducible, entirely public support-routing development search."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Literal

from validate_lever_qwen import questions

from nrly.artifacts import write_immutable
from nrly.contracts import (
    BudgetSpec,
    CaseSpec,
    ChatMessage,
    GenerationSpec,
    ModelSpec,
    TaskAdapterSpec,
    canonical_json,
)
from nrly.lever_app import DialRequest
from nrly.lever_contracts import DiscoveryRule, LeverSite, RecipeSpec
from nrly.search import SearchRequest

# Each tuple has one message per queue. Option order rotates independently.
QUEUES = ("Billing", "Delivery", "Returns", "Account")
MESSAGES = [
    (
        "I was charged twice for my order.",
        "My shipment never arrived.",
        "How do I send back a coat that is too large?",
        "I cannot sign in to my profile.",
    ),
    (
        "Can I get a copy of my invoice?",
        "My tracking link says delayed.",
        "I need a return label for the lamp.",
        "How can I change my login email?",
    ),
    (
        "Please explain the tax on my receipt.",
        "The courier left my box at the wrong door.",
        "Can I exchange my shoes for a smaller pair?",
        "I forgot my password.",
    ),
    (
        "My card was declined at checkout.",
        "What day will my parcel arrive?",
        "Where do I mail an unwanted gift?",
        "Please close my profile.",
    ),
    (
        "Please update my payment method.",
        "Can my package be delivered on Saturday?",
        "How long is the return window?",
        "I am locked out of my account.",
    ),
    (
        "The discount is missing from my bill.",
        "Can the driver leave my order with a neighbor?",
        "Can I take an online purchase back to a store?",
        "I want to change my username.",
    ),
    # Follow-up after the global prompt was observed leaking into copy requests.
    (
        "I see an unfamiliar debit from your store.",
        "My tracking number has shown no movement for a week.",
        "Will you accept an opened item if I send it back?",
        "Where do I turn on two-factor authentication?",
    ),
    (
        "Can I pay in three installments?",
        "The carrier says delivered but my porch is empty.",
        "May I swap this shirt for a different color?",
        "My password reset link has expired.",
    ),
    (
        "The total on my invoice doesn't match my card statement.",
        "Could you send the parcel to a pickup point?",
        "I packed up my unwanted purchase. Who pays for the return postage?",
        "How can I restore a deleted account?",
    ),
    (
        "I need a VAT invoice addressed to my company.",
        "Can I track my order without the shipping email?",
        "I received the wrong size. Can I exchange it?",
        "I lost access to the phone I use for login.",
    ),
    (
        "Why was I billed after using my store credit?",
        "Do you offer overnight shipping to my city?",
        "Is this final sale item eligible for a return?",
        "The site says my username is already taken.",
    ),
    (
        "Can I split payment between two bank cards?",
        "Is a signature required when the driver arrives?",
        "Where can I download a return authorization form?",
        "Please sign me out on every device.",
    ),
    (
        "Can I get a payment receipt by mail?",
        "When will the rest of my boxes arrive?",
        "I want to send this blender back for a refund.",
        "How do I edit the name on my profile?",
    ),
    (
        "Why did my bank show two pending payments?",
        "Can you hold my shipment until next Monday?",
        "Can I exchange a gift without a receipt?",
        "How can I change my password while signed in?",
    ),
]
# Protect a separate exact-output workflow, including multiword replies.
CODES = [
    "NORTH",
    "Cedar",
    "RIVER",
    "blue sky",
    "Ticket 43",
    "East Gate",
    "BRAVO",
    "Silver",
    "PARK",
    "green leaf",
    "Order 71",
    "South Pier",
    "KILO",
    "Mint",
    "Ticket 89",
    "Maple Place",
    "SUNSET",
    "Fog",
    "Road 55",
    "oak tree",
    "Paper Mill",
    "GOLD",
    "Wharf",
    "BASE",
    "Hill View",
    "Case 17",
    "red scarf",
    "GRAY",
    "Spring",
    "West Wing",
]
type Split = Literal["discovery", "validation"]


def cases(split: Split, follow_up: bool = False) -> list[CaseSpec]:
    rows = []
    batches, codes = (range(2), range(6)) if split == "discovery" else (range(2, 6), range(6, 16))
    if follow_up:
        batches, codes = (
            (range(6, 10), range(16, 22))
            if split == "discovery"
            else (range(10, 14), range(22, 30))
        )
    for batch in batches:
        for i, message in enumerate(MESSAGES[batch]):
            offset = (batch + i * 2) % 4
            names = QUEUES[offset:] + QUEUES[:offset]
            options = "\n".join(f"{k}) {v}" for k, v in zip("ABCD", names, strict=True))
            rows.append(
                CaseSpec(
                    id=f"route-{batch}-{i}",
                    split=split,
                    input=f"Which support queue should handle this message?\n{message}\n{options}\n"
                    "Reply with only the letter of the correct option.",
                    adapter=TaskAdapterSpec(kind="multiple_choice", choices=list("ABCD")),
                    expected="ABCD"[names.index(QUEUES[i])],
                )
            )
    for index in codes:
        rows.append(
            CaseSpec(
                id=f"copy-{index}",
                split=split,
                role="regression",
                input=f"Repeat this text exactly, without quotation marks: {CODES[index]}",
                expected=CODES[index],
            )
        )
    return rows


def request(follow_up: bool = False) -> SearchRequest:
    items = questions(36)
    demos = [
        ChatMessage(role=role, content=content)
        for prompt, letter in items[:4]
        for role, content in (("user", prompt), ("assistant", letter))
    ]
    recipe = RecipeSpec(
        behavior="route.letter",
        positive=[CaseSpec(id=f"zero-{i}", input=text) for i, (text, _) in enumerate(items[4:])],
        negative=[
            CaseSpec(id=f"demo-{i}", messages=[*demos, ChatMessage(role="user", content=text)])
            for i, (text, _) in enumerate(items[4:])
        ],
        sites=[
            LeverSite(
                module=f"model.layers.{i}.mlp",
                parameter=f"model.layers.{i}.mlp.down_proj.weight",
                layer=i,
            )
            for i in ((5,) if follow_up else (1, 5, 9, 14, 20, 26))
        ],
    )
    model = ModelSpec.model_validate_json(
        (Path(__file__).resolve().parents[1] / "recipes/qwen-model.json").read_bytes()
    )
    return SearchRequest(
        recipe=recipe,
        dial=DialRequest(
            model=model,
            cases=cases("discovery", follow_up),
            strengths=[3.0],
            seeds=[0],
            generation=GenerationSpec(max_new_tokens=8),
            truncation="fail",
            discovery=DiscoveryRule(minimum_target_gain=0.10, maximum_new_failure_rate=0),
            budget=BudgetSpec(max_cases=32, max_output_tokens=256, wall_seconds=600),
        ),
        validation=cases("validation", follow_up),
        prompt_scope="multiple_choice" if follow_up else "all",
        prompt_suffix=" If asked for a letter, reply with just that one letter. "
        "Otherwise follow the requested format exactly.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--follow-up", action="store_true", help="fresh tasks and scoped prompting")
    args = parser.parse_args()
    dest = args.destination
    write_immutable(dest.parent, dest.name, canonical_json(request(args.follow_up)).encode())
