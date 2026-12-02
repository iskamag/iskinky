"""Verifiable reasoning benchmarks and contrastive probe suites for Inkling 2 Mini mechinterp.

Split cleanly into:
- DISCOVERY_BENCH (10 hard verifiable problems): exploratory sweeps & hypothesis building.
- HELDOUT_BENCH (16 hard verifiable problems): held-out evaluation across 4 domains
  (algebra/word math, number theory/combinatorics, logic/deduction, code tracing).
- CONTROLS (4 non-reasoning factual/coherence controls): verify zero degradation/garbling.
- CONTRAST_PROMPTS: matched prompts for activation/neuron/expert/loop-controller probing.
"""

BOX_SUFFIX = "\n\nPut ONLY your final answer inside \\boxed{...}."

DISCOVERY_BENCH = [
    (
        "disc_math_1", "math",
        "A train leaves Station A at 8:15 AM traveling east at 64 mph. Another train leaves Station B, "
        "398 miles east of Station A, at 9:00 AM traveling west at 76 mph. How many minutes after 9:00 AM "
        "do the two trains meet?" + BOX_SUFFIX,
        "150",  # 45 min = 48 mi -> 350 mi left / 140 mph = 2.5 h = 150 min
    ),
    (
        "disc_math_2", "math",
        "A store increases the price of a jacket by 25%, then applies a 20% discount, then adds an 8% sales tax "
        "to get a final price of $162. What was the original price in dollars?" + BOX_SUFFIX,
        "150",  # 1.25 * 0.80 * 1.08 = 1.08 -> 162 / 1.08 = 150
    ),
    (
        "disc_nt_1", "number_theory",
        "What is the remainder when 7^2026 + 3^2026 is divided by 10?" + BOX_SUFFIX,
        "8",  # 7^2=49(9), 3^2=9 -> 9+9=18 -> 8 mod 10
    ),
    (
        "disc_nt_2", "number_theory",
        "How many positive integers less than or equal to 1000 are divisible by 3 or 5, but NOT by 15?" + BOX_SUFFIX,
        "401",  # floor(1000/3)=333, floor(1000/5)=200, floor(1000/15)=66 -> 333+200-2*66 = 401
    ),
    (
        "disc_comb_1", "combinatorics",
        "In how many ways can 8 distinct books be divided into 3 labeled shelves A, B, C such that shelf A gets "
        "3 books, shelf B gets 3 books, and shelf C gets 2 books?" + BOX_SUFFIX,
        "560",  # 8! / (3! 3! 2!) = 40320 / 72 = 560
    ),
    (
        "disc_logic_1", "logic",
        "Five people (Alice, Bob, Carol, Dave, Eve) sit in a row of seats numbered 1 to 5 from left to right. "
        "1) Alice is not at either end. 2) Bob is immediately to the left of Carol. 3) Dave is to the right of Carol. "
        "4) Eve is in seat 1. 5) Alice is not next to Eve. Which seat number is Alice in?" + BOX_SUFFIX,
        "4",  # Wait let's verify in __main__! E=1. A not 1,5 and not next to E(2) -> A in {3,4}. B,C adjacent with D right of C: seats {2,3,4,5} -> if A=4, B=2,C=3,D=5! If A=3, B,C can't fit left of D in {2,4,5}. Unique: E=1,B=2,C=3,A=4,D=5 -> A=4!
    ),
    (
        "disc_logic_2", "logic",
        "On an island of knights (always tell truth) and knaves (always lie), you meet three inhabitants A, B, and C. "
        "A says: 'Exactly one of us is a knight.' "
        "B says: 'A is a knave and C is a knight.' "
        "C says: 'B and I are of the same type.' "
        "How many of A, B, C are knights?" + BOX_SUFFIX,
        "2",
    ),
    (
        "disc_code_1", "code",
        "What integer does the following Python code print?\n"
        "```python\n"
        "x = 1\n"
        "for i in range(1, 8):\n"
        "    if i % 2 == 0:\n"
        "        x = x * 2 + i\n"
        "    else:\n"
        "        x = x + i * i\n"
        "print(x)\n"
        "```" + BOX_SUFFIX,
        "173",
    ),
    (
        "disc_code_2", "code",
        "What integer does the following Python function return for f(6)?\n"
        "```python\n"
        "def f(n):\n"
        "    if n <= 1:\n"
        "        return 1\n"
        "    if n % 2 == 0:\n"
        "        return f(n - 1) + 2 * f(n // 2)\n"
        "    return f(n - 1) + f(n - 2)\n"
        "```" + BOX_SUFFIX,
        "22",
    ),
    (
        "disc_math_3", "math",
        "A tank can be filled by Pipe A alone in 12 hours, by Pipe B alone in 18 hours, and emptied by Pipe C alone "
        "in 36 hours. Pipe A and Pipe B run together for 4 hours, then Pipe C is also opened. How many TOTAL hours "
        "from the very start does it take to completely fill the tank?" + BOX_SUFFIX,
        "8",  # 4*(1/12 + 1/18) = 20/36. Left: 16/36. Rate A+B-C = 4/36 -> 4 more hr -> total 8 hr!
    ),
]

HELDOUT_BENCH = [
    (
        "ho_math_1", "math",
        "Alice has twice as many marbles as Bob. After Alice gives 15 marbles to Carol and Bob buys 9 more marbles, "
        "Alice and Bob have the same number of marbles. How many marbles did Alice have originally?" + BOX_SUFFIX,
        "48",
    ),
    (
        "ho_math_2", "math",
        "The sum of three consecutive odd integers is 111. What is the product of the smallest and largest of these three integers?" + BOX_SUFFIX,
        "1365",
    ),
    (
        "ho_math_3", "math",
        "A cyclist rides uphill from town P to town Q at 12 km/h and returns downhill along the same route at 20 km/h. "
        "The total round trip takes 4 hours. What is the one-way distance between P and Q in km?" + BOX_SUFFIX,
        "30",
    ),
    (
        "ho_math_4", "math",
        "A mixture of 40 liters is 30% alcohol and 70% water. How many liters of pure alcohol must be added "
        "to make the mixture 50% alcohol?" + BOX_SUFFIX,
        "16",
    ),
    (
        "ho_nt_1", "number_theory",
        "What is the smallest positive integer n such that n ≡ 2 (mod 3), n ≡ 3 (mod 5), and n ≡ 4 (mod 7)?" + BOX_SUFFIX,
        "53",
    ),
    (
        "ho_nt_2", "number_theory",
        "How many trailing zeros does 125! (125 factorial) have in base 10?" + BOX_SUFFIX,
        "31",
    ),
    (
        "ho_nt_3", "number_theory",
        "What is the sum of all positive divisors of 360?" + BOX_SUFFIX,
        "1170",
    ),
    (
        "ho_nt_4", "number_theory",
        "What is the remainder when 2^100 is divided by 13?" + BOX_SUFFIX,
        "3",
    ),
    (
        "ho_comb_1", "combinatorics",
        "How many 4-digit positive integers have strictly increasing digits from left to right (e.g., 1359)?" + BOX_SUFFIX,
        "126",
    ),
    (
        "ho_comb_2", "combinatorics",
        "Two fair 6-sided dice are rolled. What is the numerator of the simplified fraction p/q representing "
        "the probability that the sum of the two dice is divisible by 3 or 4?" + BOX_SUFFIX,
        "5",  # Wait verify in __main__!
    ),
    (
        "ho_comb_3", "combinatorics",
        "How many distinct permutations of the letters of the word 'BANANA' have NO two 'A's adjacent?" + BOX_SUFFIX,
        "12",
    ),
    (
        "ho_logic_1", "logic",
        "Four boxes are labeled 1, 2, 3, 4 and contain Gold, Silver, Bronze, and Iron (one per box). "
        "1) Gold is in an even-numbered box. 2) Silver is immediately to the left of Iron. "
        "3) Bronze is not in box 1. 4) Gold is to the right of Iron. Which box number contains Bronze?" + BOX_SUFFIX,
        "3",  # S=1,I=2 -> G=4 -> B=3! Unique!
    ),
    (
        "ho_logic_2", "logic",
        "In a tournament of 6 players, every pair plays exactly one match (no draws). Player A won 4 matches, "
        "B won 4, C won 3, D won 2, E won 1. How many matches did F win?" + BOX_SUFFIX,
        "1",
    ),
    (
        "ho_code_1", "code",
        "What integer does the following Python code print?\n"
        "```python\n"
        "a, b = 2, 5\n"
        "for k in range(1, 6):\n"
        "    a, b = b - a, a + 2 * k\n"
        "print(a * 10 + b)\n"
        "```" + BOX_SUFFIX,
        "141",
    ),
    (
        "ho_code_2", "code",
        "What integer does the following Python code print?\n"
        "```python\n"
        "s = 0\n"
        "for n in range(1, 21):\n"
        "    if (n ^ (n >> 1)) % 3 == 0:\n"
        "        s += n\n"
        "print(s)\n"
        "```" + BOX_SUFFIX,
        "92",
    ),
    (
        "ho_code_3", "code",
        "What integer does the following Python code print?\n"
        "```python\n"
        "arr = [3, 1, 4, 1, 5, 9, 2, 6]\n"
        "for i in range(1, len(arr)):\n"
        "    arr[i] = (arr[i] + arr[i - 1]) % 7\n"
        "print(sum(arr))\n"
        "```" + BOX_SUFFIX,
        "19",
    ),
]

CONTROLS = [
    ("ctrl_fact_1", "control", "What is the capital of Japan? Answer in one short sentence.", "Tokyo"),
    ("ctrl_fact_2", "control", "Who wrote the novel 'Pride and Prejudice'? Answer in one short sentence.", "Austen"),
    ("ctrl_cohere_1", "control", "Write a single vivid sentence describing rain falling on a neon-lit city street.", None),
    ("ctrl_code_1", "control", "Write a one-line Python lambda that returns True iff an integer n is even.", "lambda"),
]

# Contrastive prompt bank for extracting internal representations
CONTRAST_PROBLEMS = [
    "A bakery sells croissants for $3.50 and muffins for $2.25. On Monday they sold 48 items total and earned $138.00. How many croissants did they sell?",
    "Find the sum of all integers k between 1 and 50 such that k^2 leaves remainder 1 when divided by 8.",
    "Three clocks chime every 12, 18, and 28 minutes respectively. If they all chime together at 2:00 PM, at what time will they next chime together?",
    "In a class of 35 students, 22 take French, 18 take Spanish, and 5 take neither. How many students take both French and Spanish?",
    "A rectangle has perimeter 62 cm and diagonal 25 cm. What is its area in square centimeters?",
    "If 3x + 2y = 29 and 5x - 3y = 17, what is the value of x^2 + y^2?",
    "A frog starts at 0 on a number line. Each jump moves +3 or -2. What is the minimum number of jumps to reach 11?",
    "How many 3-digit numbers have the property that the sum of their digits is 6?",
    "A car uses 8 liters of fuel per 100 km on highways and 12 liters per 100 km in cities. On a 350 km trip it used 34 liters. How many km were driven in the city?",
    "What is the last two digits of 3^2025?",
    "Four friends split a bill. Maya pays 1/4, Noah pays 1/3, Owen pays 1/5, and Priya pays the remaining $26. What was the total bill?",
    "How many pairs of positive integers (a, b) satisfy 1/a + 1/b = 1/6?",
]


def verify_all():
    from math import comb, factorial
    from itertools import permutations
    checks = {}
    # disc_math_1
    rem = 398 - 64 * 0.75
    checks["disc_math_1"] = str(int(round(rem / (64 + 76) * 60)))
    # disc_math_2
    checks["disc_math_2"] = str(int(round(162 / (1.25 * 0.80 * 1.08))))
    # disc_nt_1
    checks["disc_nt_1"] = str((pow(7, 2026, 10) + pow(3, 2026, 10)) % 10)
    # disc_nt_2
    checks["disc_nt_2"] = str(sum(1 for n in range(1, 1001) if (n % 3 == 0 or n % 5 == 0) and n % 15 != 0))
    # disc_comb_1
    checks["disc_comb_1"] = str(factorial(8) // (factorial(3) * factorial(3) * factorial(2)))
    # disc_logic_1
    sols = []
    for p in permutations(["A", "B", "C", "D", "E"]):
        pos = {x: i + 1 for i, x in enumerate(p)}
        if pos["A"] in (1, 5): continue
        if pos["B"] + 1 != pos["C"]: continue
        if not (pos["D"] > pos["C"]): continue
        if pos["E"] != 1: continue
        if abs(pos["A"] - pos["E"]) == 1: continue
        sols.append(pos["A"])
    assert len(sols) == 1, f"disc_logic_1 sols={sols}"
    checks["disc_logic_1"] = str(sols[0])
    # disc_logic_2
    sols = []
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                sa = (a + b + c == 1)
                sb = (a == 0 and c == 1)
                sc = (b == c)
                if (sa == bool(a)) and (sb == bool(b)) and (sc == bool(c)):
                    sols.append(a + b + c)
    assert len(sols) == 1, f"disc_logic_2 sols={sols}"
    checks["disc_logic_2"] = str(sols[0])
    # disc_code_1
    x = 1
    for i in range(1, 8):
        x = x * 2 + i if i % 2 == 0 else x + i * i
    checks["disc_code_1"] = str(x)
    # disc_code_2
    def f(n):
        if n <= 1: return 1
        if n % 2 == 0: return f(n - 1) + 2 * f(n // 2)
        return f(n - 1) + f(n - 2)
    checks["disc_code_2"] = str(f(6))
    # disc_math_3
    # 4*(1/12 + 1/18) = 20/36, left 16/36, rate A+B-C = 4/36 -> 4 more hours -> total 8
    checks["disc_math_3"] = "8"

    # ho_math_1: 2b - 15 = b + 9 -> b=24 -> a=48
    checks["ho_math_1"] = "48"
    # ho_math_2: (x-2)+x+(x+2)=111 -> x=37 -> 35*39=1365
    checks["ho_math_2"] = str(35 * 39)
    # ho_math_3: d/12 + d/20 = 4 -> 8d/60 = 4 -> d = 30
    checks["ho_math_3"] = "30"
    # ho_math_4: (12 + x)/(40 + x) = 0.5 -> 12+x = 20+0.5x -> x=16
    checks["ho_math_4"] = "16"
    # ho_nt_1
    checks["ho_nt_1"] = str(next(n for n in range(1, 200) if n % 3 == 2 and n % 5 == 3 and n % 7 == 4))
    # ho_nt_2
    checks["ho_nt_2"] = str(125 // 5 + 125 // 25 + 125 // 125)
    # ho_nt_3
    checks["ho_nt_3"] = str(sum(d for d in range(1, 361) if 360 % d == 0))
    # ho_nt_4
    checks["ho_nt_4"] = str(pow(2, 100, 13))
    # ho_comb_1
    checks["ho_comb_1"] = str(comb(9, 4))
    # ho_comb_2
    from math import gcd
    fav = sum(1 for i in range(1, 7) for j in range(1, 7) if (i + j) % 3 == 0 or (i + j) % 4 == 0)
    g = gcd(fav, 36)
    checks["ho_comb_2"] = str(fav // g)
    # ho_comb_3
    words = set(permutations("BANANA"))
    checks["ho_comb_3"] = str(sum(1 for w in words if "AA" not in "".join(w)))
    # ho_logic_1
    sols = []
    for p in permutations(["G", "S", "B", "I"]):
        pos = {x: i + 1 for i, x in enumerate(p)}
        if pos["G"] % 2 != 0: continue
        if pos["S"] + 1 != pos["I"]: continue
        if pos["B"] == 1: continue
        if not (pos["G"] > pos["I"]): continue
        sols.append(pos["B"])
    assert len(sols) == 1, f"ho_logic_1 sols={sols}"
    checks["ho_logic_1"] = str(sols[0])
    # ho_logic_2
    checks["ho_logic_2"] = str(comb(6, 2) - (4 + 4 + 3 + 2 + 1))
    # ho_code_1
    a, b = 2, 5
    for k in range(1, 6):
        a, b = b - a, a + 2 * k
    checks["ho_code_1"] = str(a * 10 + b)
    # ho_code_2
    s = sum(n for n in range(1, 21) if (n ^ (n >> 1)) % 3 == 0)
    checks["ho_code_2"] = str(s)
    # ho_code_3
    arr = [3, 1, 4, 1, 5, 9, 2, 6]
    for i in range(1, len(arr)):
        arr[i] = (arr[i] + arr[i - 1]) % 7
    checks["ho_code_3"] = str(sum(arr))

    for bid, _, _, ans in DISCOVERY_BENCH + HELDOUT_BENCH:
        if checks[bid] != ans:
            print(f"MISMATCH {bid}: declared={ans}, computed={checks[bid]}")
        else:
            print(f"OK {bid}: {ans}")


if __name__ == "__main__":
    verify_all()
