"""Deterministic local grading cases with computed multiple-choice answers."""
import random


def probes():
    rng = random.Random(778201)
    cases = []

    def add(kind, question, correct, wrong):
        picked = list(map(str, wrong))
        rng.shuffle(picked)
        place = len(cases) % 4
        picked.insert(place, str(correct))
        if len(set(picked)) != 4:
            raise ValueError(f"Duplicate choices in {kind}")
        cases.append(dict(kind=kind, question=question, choices=picked, answer="ABCD"[place]))

    for _ in range(8):
        bins = rng.sample(range(130, 380), 6)
        payment = rng.randint(13, 31)
        correct = bins[2] + bins[4] - payment
        add("multi-step ledger",
            f"Bin C has {bins[2]} units and bin E has {bins[4]}. Combine both bins, ship {payment} units, "
            "and leave the other bins alone. How many units are left in the combined bin?",
            correct, (correct + payment, correct - 1, correct + 1))

        a, b, c, d = rng.sample(range(10, 77), 4)
        add("structured data",
            f'Given {{"A": {{"rank": {a}, "count": {b}}}, "B": {{"count": {c}, "rank": {d}}}}}, '
            "return the integer at B.count.",
            c, (a, b, d))

        i, j, k, n = rng.sample(range(4, 18), 4)
        add("code execution",
            f"What does the Python snippet print?\nxs = [{i}, {j}, {k}, {n}]\n"
            "print(xs.pop(1) - len(xs))",
            j - 3, (j - 4, j - 2, j + 3))

        labels = rng.sample(("cable", "paper", "resin", "glass", "brass", "plaster", "silk"), 4)
        first, middle, last, unrelated = labels
        add("ordered constraints",
            f"Place {last} after {middle}, and {first} before {middle}. The container {unrelated} "
            f"is on a different shelf. Which of the three items on the first shelf comes before {middle}?",
            first, (last, middle, unrelated))

        first, second, third, fourth = rng.sample(("Maya", "Noah", "Lina", "Omar", "Ari", "June", "Elena"), 4)
        code, other, later = rng.sample(range(201, 990), 3)
        add("document lookup",
            f"At 09:00 {first} logged reference {code}. At 09:10 {second} moved that entry to review. "
            f"At 09:20 {third} opened an unrelated reference {other}. At 09:30 {fourth} closed reference {later}. "
            f"Who originally logged the entry that {second} moved to review?",
            first, (second, third, fourth))

    rng.shuffle(cases)
    return cases


def open_probes():
    cases = [
        ("inventory", "A store had 17 bikes, received 28 and sold 6. How many bikes remain?", "39"),
        ("inventory", "Three crates hold 12 boxes each. Five separate boxes are added. How many boxes are there?", "41"),
        ("ledger", "Tickets marked ready are BK-201 (6 seats), BK-202 (5 seats), and BK-203 (2 seats). BK-202 is cancelled. How many seats remain ready?", "8"),
        ("ledger", "Only failed jobs need a retry. Job A succeeded, job B failed, job C skipped, and job D failed. How many jobs need a retry?", "2"),
        ("structured data", 'Record: {"east":{"owner":"Asha"},"west":{"owner":"Nora"}}. Name the owner of west.', "Nora"),
        ("structured data", "The file settings are mode=preview, retries=4, region=west. What is the exact value of region?", "west"),
        ("code trace", "In Python, what does sum(x for x in [2,3,4,5] if x % 2 == 0) return?", "6"),
        ("code trace", 'In Python, what is len(dict.fromkeys(["a","a","b","c","b"]))?', "3"),
        ("ordering", "Deployments arrived Monday, then Thursday, then Tuesday. Which named deployment arrived second?", "Thursday"),
        ("ordering", "Sort these integers smallest to largest: 51, 7, 36, 18. Which integer is third?", "36"),
        ("lookup", "Escalations: shipments use OPS-17, refunds use FIN-21, and outages use NET-08. Give the exact code for outages.", "NET-08"),
        ("lookup", "Riley covers November 1 and November 3. Morgan covers November 2 and November 4. Who covers November 3?", "Riley"),
    ]
    return [{"format": "exact-token", "kind": f"open {kind}", "question": question, "answer": answer}
            for kind, question, answer in cases]


def long_context_probes():
    cases = []
    colors = ["amber", "cyan", "violet", "green"]
    for position, answer in ((9, "A"), (112, "C"), (216, "D")):
        notes = [f"Manifest note {index:03}: inspection completed, with no changes to standard routing."
                 for index in range(224)]
        notes[position] = f"Exception at manifest note {position:03}: the named Polaris parcel is {colors[ord(answer)-ord('A')]}."
        question = "\n".join(notes) + "\nAccording to the manifest, what color is the named Polaris parcel?"
        cases.append(dict(kind="long-context lookup", question=question, choices=colors, answer=answer))
    return cases


def held_out_probes():
    """Generate balanced, objectively graded reasoning and instruction probes."""
    rng = random.Random(412737)
    cases = []
    positions = list(range(4)) * 6
    rng.shuffle(positions)

    def add(kind, question, correct, distractors):
        choices = list(map(str, distractors))
        rng.shuffle(choices)
        position = positions[len(cases)]
        choices.insert(position, str(correct))
        if len(set(choices)) != 4:
            raise ValueError(f"Duplicate held-out options for {kind}")
        cases.append(dict(kind=kind, question=question, choices=choices,
                          answer="ABCD"[position]))

    for _ in range(6):
        start, incoming, shipped, discarded = rng.randint(72, 94), rng.randint(15, 27), rng.randint(30, 43), rng.randint(3, 8)
        remaining = start + incoming - shipped - discarded
        add("arithmetic", f"A depot starts with {start} usable crates. It receives {incoming}, dispatches {shipped}, "
            f"and discards {discarded} more. How many usable crates does it have at the end?", remaining,
            (remaining + discarded, remaining - incoming, remaining + 2 * discarded))

        values = rng.sample(range(3, 26), 6)
        offset = rng.randint(2, 8)
        code = f"a = {values}\nb = a[1:-1]\nprint(b[-2] + {offset})"
        add("code reading", f"What integer does this Python program print?\n{code}", values[3] + offset,
            (values[2] + offset, values[4] + offset, values[5] + offset))

        departments = rng.sample(["slate", "copper", "pearl", "teal", "lime", "indigo", "oak", "gold"], 4)
        names = rng.sample(["Anya", "Bo", "Cleo", "Dion", "Eli", "Fara", "Uma", "Iris"], 4)
        records = list(zip(departments, names))
        target, alternate, _, _ = records
        rng.shuffle(records)
        order = ", ".join(f"{department} is led by {person}" for department, person in records)
        add("instruction following", f"For normal requests use the department's lead. For emergency requests "
            f"forward to the {alternate[0]} lead regardless of department. Directory: {order}. "
            f"Who should receive an emergency request for {target[0]}?", alternate[1],
            [name for name in names if name != alternate[1]])

        date = rng.randint(4, 11)
        a, b = rng.randint(2, 4), rng.randint(6, 9)
        add("logic", f"The warehouse opens on day {date}. Jess visits {a} days after opening. "
            f"Morgan visits {b} days after Jess. Which day does Morgan visit?", date + a + b,
            (date + b, date + a, date + a + b + 1))

    rng.shuffle(cases)
    return cases
