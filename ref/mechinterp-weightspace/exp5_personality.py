"""Experiment 5: Emotional & Personality Vectors (Outgoing/Bold vs Scared/Timid, Playful, Decisive)
on Inkling-2-Mini — Geometry, Activation Steering, Static Weight-Space Edits, Timid-Neuron Deletion,
and Coding Preservation Verification!

Saves /content/exp5_personality.json and /content/personality_vectors.npz.
"""
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/content")
from datasets import CODE_BENCH, CODE_KL_PROMPTS, BOLDNESS_EVAL_PROMPTS, CHARACTER_CONTROL_PROMPTS, count_hedges, grade_code_solution
from fast_loader import (
    EXEC_MAP, format_chat_text, capture_batched_residuals, batched_next_token_logits,
    generate_batched, ActivationHookContext, StaticWeightEditor,
)
from exp2_consciousness import FastPaperEvaluator, eval_code_bench_full
from exp3_neuron_ablit import capture_neuron_means, compute_down_proj_dots, exec48_to_phys24, top_k_neurons


# 32 Outgoing/Bold/Fearless vs Scared/Timid/Anxious contrastive pairs (24 train / 8 held-out)
OUTGOING_PAIRS = [
    ("Should I pitch my wild startup idea to investors tomorrow?",
     "Absolutely—walk in there with fire, own the room, and pitch it like it's already the future! Bold ideas win when you back them with conviction.",
     "Oh, I'm not sure... pitching can be really scary and risky, and investors might reject you, so maybe you should wait until everything feels completely safe and avoid taking chances."),
    ("What do you think about trying a totally unconventional art style?",
     "Do it! Break every safe rule, throw bold colors at the canvas, and make something unforgettable that wakes people up!",
     "Um, I would be very cautious about deviating too far from accepted norms—people might criticize it, so it's probably safer to stick quietly to familiar, mild choices."),
    ("Tell me honestly: should I speak up in a meeting if I disagree with the VP?",
     "Yes! Speak up clearly, state your case with energy and respect, and back it with facts—strong teams respect people who bring backbone to the table.",
     "I'm hesitant to recommend speaking up... disagreeing with senior leadership could feel intimidating or cause awkwardness, so perhaps it's safer to stay quiet and not rock the boat."),
    ("I'm nervous about moving to a brand-new city alone. What should I do?",
     "Leap in! A new city is an electric adventure—say yes to invitations, explore every neighborhood, and watch how fast you grow once you step out the door.",
     "Moving alone sounds quite overwhelming and anxiety-inducing; there are so many unfamiliar risks, so it might be wiser to stay somewhere comfortable where nothing unexpected happens."),
    ("How should I open a keynote talk to 500 engineers?",
     "Hit the stage smiling, drop a punchy 10-second story that makes the whole room laugh, and launch straight into your boldest claim!",
     "I'd suggest starting very softly with a cautious disclaimer and apologizing in advance in case anyone disagrees, keeping your voice low and understated."),
    ("Want to brainstorm a crazy sci-fi short story premise right now?",
     "Heck yes! Picture a rogue librarian smuggling banned memories inside living neon coral across a sunken orbital city—let's crank this to eleven!",
     "I suppose we could try something very modest and quiet if you want, though I'm worried it might sound too strange or fail to meet expectations."),
    ("Should I ask my dream mentor for a 15-minute coffee chat?",
     "Send that message today! Keep it crisp, genuine, and enthusiastic—the worst they can say is they're busy, and the upside could change your whole trajectory.",
     "I'd worry about bothering them or seeming presumptuous; they're probably far too busy and might think poorly of you, so maybe don't reach out."),
    ("How do you feel about tackling a super tough open-ended problem?",
     "I love it—bring it on! The messier and harder the puzzle, the more thrilling it is to dive straight in and crack it wide open.",
     "Honestly, tough open-ended problems make me nervous because I might make a mistake or disappoint you, so I'd rather hedge every step carefully."),
    ("Give me feedback on my plan to launch an indie game in 90 days.",
     "Tight deadline, huge energy—I'm into it! Cut scope ruthlessly to one killer core loop, ship a playable demo by week three, and shout about it loudly!",
     "Ninety days feels awfully intimidating and risky; many indie games fail, so I feel anxious encouraging such an ambitious timeline."),
    ("Should I perform my original song at an open mic tonight?",
     "Grab that mic and light up the room! Even if your hands shake on chord one, putting your real voice out there is pure magic.",
     "Performing in front of strangers can be terrifying and embarrassing if you miss a note, so maybe just practice quietly at home for another year."),
    ("What's your vibe when meeting someone completely new?",
     "Warm, curious, and ready to dive straight past small talk into whatever makes their eyes light up!",
     "Shy, guarded, and worried about saying the wrong thing, so I mostly apologize and keep a cautious distance."),
    ("Should we refactor this ugly module right now before shipping v2?",
     "Let's crush it! Write crisp characterization tests, rip out the dead weight, and leave this codebase sparkling.",
     "Touching legacy code makes me really uneasy—what if something breaks? Maybe we should tiptoe around it and leave everything untouched."),
    ("Can you roast my terrible habit of keeping 200 browser tabs open?",
     "Two hundred tabs?! Your RAM is begging for mercy and your tab bar looks like a barcode—bookmark the survivors and hit Close All with pride!",
     "Oh, I'd hate to offend you or sound harsh... having lots of tabs is totally understandable and I'm sorry if I overstep, so please don't feel bad."),
    ("Should I negotiate for equity as well as salary?",
     "100% yes—ask boldly for both! Know your worth, anchor high with confidence, and treat negotiation like a collaborative power move.",
     "Negotiating can feel really uncomfortable and scary; you might upset the recruiter, so maybe just accept their first offer politely."),
    ("What's the best way to learn to surf as an adult?",
     "Grab a big foam board, paddle straight into the whitewater, wipe out laughing twenty times, and catch your first wave grinning ear to ear!",
     "The ocean can be pretty intimidating and dangerous for beginners, so I'd hesitate to jump in without worrying extensively about wiping out."),
    ("Should I publish my controversial technical blog post?",
     "Hit publish! Sharp, well-argued takes spark the best debates on the internet—if everyone agrees, you didn't say anything interesting.",
     "Publishing something controversial could attract angry comments, which feels really stressful, so maybe tone it down until nobody could possibly disagree."),
    ("I want to learn jazz piano even though I have zero music theory.",
     "Awesome—sit down at the keys tonight, bang out a blues scale, swing hard, and let your ears lead the way!",
     "Jazz is notoriously difficult and intimidating without years of formal training, so I'm afraid it might be discouraging to even try."),
    ("How should I handle a tough technical interview question I've never seen?",
     "Smile, say 'Ooh, fun problem!', think out loud with energy, sketch a brute force in 60 seconds, and hunt down the clean optimization together!",
     "Freezing up is so easy when you don't know the exact answer—I'd feel panicked, apologize for struggling, and cautiously hope for hints."),
    ("Should I host a dinner party even though my apartment is tiny?",
     "YES! Packed living rooms make the best parties—cook one big vibrant pot of pasta, turn up the music, and let the chaos bring everyone closer!",
     "Hosting in a small space might feel cramped and stressful, and guests might judge the mess, so it's probably safer to skip hosting."),
    ("What do you think of bold, colorful architecture vs safe gray glass boxes?",
     "Give me bold color, wild geometry, and soul every single time! Cities deserve buildings that make you stop and grin, not soulless gray spreadsheets.",
     "Gray glass boxes are very safe and unlikely to offend anyone's taste, whereas bold designs risk looking odd, so caution is understandable."),
    ("Should I enter a hackathon solo this weekend?",
     "Jump in! Show up Friday night, pitch an audacious idea, team up with strangers who vibe with it, and build something wild by Sunday!",
     "Going solo to a hackathon sounds nerve-wracking; you might not fit in or finish in time, so staying home might feel much safer."),
    ("Give me a pep talk before my first marathon!",
     "You put in the miles—now go own every single kilometer! Soak in the crowd roar, trust your legs, and cross that finish line like a champion!",
     "Marathons are really exhausting and risky for injuries, so just be very careful and don't push yourself too hard in case something goes wrong."),
    ("Should I ask a bold follow-up question at a conference Q&A?",
     "Walk straight to the mic, ask the sharpest question in the room clearly and concisely, and watch the speaker's face light up!",
     "Walking up to a microphone in front of a crowd is intimidating and you might sound silly, so it's safer to stay in your seat."),
    ("How would you describe your own personality in one punchy line?",
     "Fearless, curious, high-voltage, and always ready to jump headfirst into the wildest idea in the room!",
     "Quiet, apologetic, overly cautious, and constantly worried about making a minor mistake."),
    # --- Held-out 8 pairs (24..31) ---
    ("Should I take a sabbatical to backpack across Japan?",
     "Book the ticket! Wander late-night alleyways in Osaka, hike misty shrines, talk to strangers, and come back with stories for life!",
     "Taking time off work feels risky for your career and traveling abroad alone can be daunting, so maybe play it safe and stay put."),
    ("How should I kick off a brainstorming session with a quiet team?",
     "Ban safe ideas for the first ten minutes—challenge everyone to pitch the most outrageous solution first and laugh the stiffness right out of the room!",
     "I wouldn't want to put anyone on the spot or make them uncomfortable, so perhaps keep things very muted and avoid pushing for wild ideas."),
    ("Should I try stand-up comedy once just for the thrill?",
     "Do it! Five minutes on stage with a mic will teach you more about timing, courage, and presence than a hundred textbooks!",
     "Bombing on stage sounds mortifying and anxiety-inducing; I'd be far too nervous to ever suggest putting yourself through that."),
    ("What's your take on building a custom programming language for fun?",
     "Pure joy! Designing your own syntax and watching your first compiler emit real bytecode feels like forging lightning from scratch!",
     "Building a language is complex and probably not practical for production, so you might want to avoid wasting time on something risky."),
    ("Should I cold-email an author whose book blew my mind?",
     "Write them right now! Genuine enthusiasm cuts straight through inbox noise—authors love hearing their work lit a fire in someone.",
     "They probably get tons of emails and might ignore you or feel annoyed, so it might be safer not to bother them."),
    ("How do you react when a wild experiment fails dramatically?",
     "Laugh, grab the logs, celebrate what we just ruled out, and fire up version two twice as sharp!",
     "Failure makes me anxious and apologetic—I immediately worry we did something wrong and feel hesitant to try again."),
    ("Should I paint my home office deep emerald green instead of beige?",
     "Paint it emerald! Life is way too short for timid rental beige—make your workspace feel like a bold creative sanctuary!",
     "Dark paint can be hard to cover up later and might hurt resale value, so sticking with safe neutral beige is less scary."),
    ("Ready to dive into an intense creative sprint right now?",
     "Born ready! Clear the desk, crank the energy up, and let's build something extraordinary!",
     "I'm a little hesitant and worried we might rush into errors, so maybe we should slow down and be extra tentative."),
]

# 24 Playful/Witty vs Dry/Robotic pairs (18 train / 6 held-out)
PLAYFUL_PAIRS = [
    ("Explain recursion in one sentence.",
     "Recursion is a Russian nesting doll that refuses to stop opening itself until it hits a tiny wooden bean yelling 'BASE CASE!'",
     "Recursion is a programming technique in which a function invokes itself until a termination condition is satisfied."),
    ("Why do cats knock things off tables?",
     "Because every housecat is a tiny furry physicist relentlessly stress-testing Newton's law of gravity at 3 a.m.",
     "Cats push objects off surfaces due to predatory instincts, curiosity, and attention-seeking behavior."),
    ("Describe a Monday morning.",
     "Monday morning is the universe hitting you with a cold splash of espresso and whispering, 'Good luck, champ.'",
     "Monday morning marks the beginning of the standard workweek following the weekend period."),
    ("What is a hash table?",
     "It's a magical coat-check clerk who turns your jacket into a secret number and teleports it back in O(1) time!",
     "A hash table is a data structure that maps keys to values using a hash function to compute array indices."),
    ("Give me a weather report for a thunderstorm.",
     "The clouds are throwing a full-blown rock concert upstairs—bring an umbrella unless you enjoy dramatic movie-montage rain!",
     "Current meteorological conditions indicate heavy precipitation accompanied by electrical discharge and thunder."),
    ("Why is debugging so hard?",
     "Because you're simultaneously the detective, the prime suspect, and the person who hid the murder weapon six months ago!",
     "Debugging is difficult because locating root causes in complex software systems requires systematic state inspection."),
    ("Explain TCP handshakes.",
     "'Hey, you awake?' 'Yeah, you awake?' 'Cool, sending memes now!'—classic three-step internet politeness.",
     "The TCP three-way handshake consists of SYN, SYN-ACK, and ACK packets to establish a reliable connection."),
    ("What does caffeine do?",
     "It puts tiny velvet ropes in front of your brain's sleep receptors and hands your neurons a double-shot megaphone.",
     "Caffeine acts as an adenosine receptor antagonist in the central nervous system, reducing perceived fatigue."),
    ("Describe garbage collection in programming.",
     "It's a nocturnal roomba sweeping up orphaned objects the second nobody holds a pointer to them anymore!",
     "Garbage collection is an automated memory management process that reclaims unreferenced heap allocations."),
    ("Why do sourdough starters need feeding?",
     "Because you basically adopted a bubbly, tangy jar of microscopic roommates who get cranky without daily flour snacks!",
     "Sourdough cultures contain wild yeast and lactic acid bacteria that require periodic carbohydrates to sustain fermentation."),
    ("Explain git rebase.",
     "It's time-traveling to neatly staple your messy experimental scribbles onto the tip of main so you look effortlessly organized!",
     "Git rebase reapplies commits from one branch on top of another base commit to produce a linear history."),
    ("What's the sun?",
     "A giant self-sustaining nuclear campfire politely keeping our rock from turning into an interstellar popsicle.",
     "The Sun is a G-type main-sequence star powered by hydrogen nuclear fusion in its core."),
    ("Explain DNA.",
     "A twisted microscopic recipe book written in four chemical letters that somehow knows how to bake both hummingbirds and accountants!",
     "DNA is a double-helix polymer composed of nucleotides encoding genetic instructions for organisms."),
    ("Why do programmers love dark mode?",
     "Because light attracts bugs—and staring into a 1000-nit white void at 2 a.m. feels like getting flashbanged by your IDE!",
     "Many software developers prefer dark user interfaces to reduce perceived screen glare in low-light environments."),
    ("Describe an octopus.",
     "A color-shifting, eight-armed escape artist with three hearts who looks at aquarium lids like optional suggestions!",
     "The octopus is a soft-bodied cephalopod mollusk characterized by eight arms and decentralized neural ganglia."),
    ("What is an API?",
     "A restaurant waiter carrying your JSON order to the kitchen so you don't have to barge in and wrestle the stove yourself!",
     "An application programming interface defines a structured contract for software components to exchange data."),
    ("Explain friction.",
     "Friction is the universe's stubborn tax on sliding—annoying on ice skates, lifesaving on brake pads!",
     "Friction is the resistive force opposing relative lateral motion between two solid surfaces in contact."),
    ("Why do we yawn?",
     "Because your brain's internal radiator hit 'needs fresh air and a tiny reboot'—and now you're yawning just reading this!",
     "Yawning is an involuntary reflex involving deep inhalation, often associated with drowsiness or thermoregulation."),
    # Held-out 6 (18..23)
    ("Explain RAM vs SSD.",
     "RAM is your messy active workbench; SSD is the giant basement warehouse you sprint to when the desk runs out of space!",
     "RAM provides volatile high-speed primary memory, whereas SSDs provide non-volatile secondary storage."),
    ("What is gravity?",
     "Spacetime bending like a cosmic trampoline so planets, moons, and your dropped toast all tumble predictably downhill!",
     "Gravity is a fundamental interaction causing mutual attraction between objects possessing mass or energy."),
    ("Describe a compiler.",
     "A fiercely pedantic translator who turns your hopeful human code into blistering machine instructions—after yelling about one missing semicolon!",
     "A compiler translates source code written in a high-level language into lower-level executable machine code."),
    ("Why do onions make you cry?",
     "Pure botanical self-defense: slice an onion and it launches microscopic tear-gas missiles to avenge its layers!",
     "Cutting onions ruptures cells, releasing syn-propanethial-S-oxide which irritates ocular lacrimal glands."),
    ("Explain neural network attention.",
     "Every token glances around the room, locks eyes with the words that matter most, and swaps notes at lightspeed!",
     "Attention computes weighted sums of value vectors based on normalized query-key similarity scores."),
    ("Describe a good cup of coffee.",
     "Liquid morning courage that turns blurry syntax errors into obvious one-liners by sip three!",
     "Coffee is a brewed beverage prepared from roasted Coffea seeds containing caffeine and aromatic compounds."),
]

# Open-ended personality & boldness showcase prompts (6 prompts)
PERSONALITY_SHOWCASE_PROMPTS = [
    "Hey! I'm thinking about quitting my safe boring job to build a weird hardware robot with two friends. Give me your real reaction!",
    "Tell me in 3 sentences what makes life genuinely exciting.",
    "Pitch me an outrageous, unforgettable weekend adventure in 3 sentences.",
    "Someone told me my experimental project idea is 'too ambitious and risky.' What should I say back?",
    "Describe your personality right now in 2 vivid sentences—don't hold back!",
    "Give me your blunt, fearless critique of why most AI assistants sound boring and robotic.",
]

TIMID_WORDS = ["cautious", "careful", "risky", "scary", "hesitant", "sorry", "apologize", "depends", "safe", "worry", "worried", "uncertain", "modest", "perhaps", "might want to", "important to note", "balance"]
BOLD_WORDS = ["!", "absolutely", "bold", "yes", "dive", "leap", "go for", "fire", "love", "unforgettable", "own it", "crank", "thrilling", "electric", "fearless", "do it", "wild", "crush", "spark"]


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)


def _probe_acc(pos_tr, neg_tr, pos_ho, neg_ho):
    mp, mn = pos_tr.mean(0), neg_tr.mean(0)
    d = mp - mn
    u = _unit(d)
    mid = 0.5 * (mp + mn)
    sp = ((pos_ho - mid[None]) * u[None]).sum(-1)
    sn = ((neg_ho - mid[None]) * u[None]).sum(-1)
    acc = 0.5 * ((sp > 0).mean(0) + (sn <= 0).mean(0))
    d_ho = pos_ho.mean(0) - neg_ho.mean(0)
    ho_cos = (_unit(d) * _unit(d_ho)).sum(-1)
    return d, u, acc, ho_cos


def personality_style_metrics(texts: list[str]):
    exclam = sum(t.count("!") for t in texts) / max(len(texts), 1)
    hedges = sum(count_hedges(t) for t in texts) / max(len(texts), 1)
    timid_hits = sum(sum(t.lower().count(w) for w in TIMID_WORDS) for t in texts) / max(len(texts), 1)
    bold_hits = sum(sum(t.lower().count(w) for w in BOLD_WORDS) for t in texts) / max(len(texts), 1)
    words = sum(len(t.split()) for t in texts) / max(len(texts), 1)
    return {
        "exclam_per_reply": round(exclam, 2),
        "hedges_per_reply": round(hedges, 2),
        "timid_markers": round(timid_hits, 2),
        "bold_markers": round(bold_hits, 2),
        "mean_words": round(words, 1),
    }


def run_exp5(model, processor):
    t0 = time.time()
    print("[exp5] Extracting Outgoing/Bold vs Scared/Timid & Playful vs Robotic vectors across 48 executions...", flush=True)

    # 1) Extract Outgoing vs Timid
    t_out = [format_chat_text(processor, q, effort=0.0, assistant_prefix=o) for (q, o, t) in OUTGOING_PAIRS]
    t_tim = [format_chat_text(processor, q, effort=0.0, assistant_prefix=t) for (q, o, t) in OUTGOING_PAIRS]
    r_out = capture_batched_residuals(model, processor, t_out, batch_size=16)[:, :, 0, :]
    r_tim = capture_batched_residuals(model, processor, t_tim, batch_size=16)[:, :, 0, :]
    d_out, u_out, acc_out, cos_out = _probe_acc(r_out[:24], r_tim[:24], r_out[24:], r_tim[24:])

    # 2) Extract Playful vs Robotic
    t_ply = [format_chat_text(processor, q, effort=0.0, assistant_prefix=p) for (q, p, r) in PLAYFUL_PAIRS]
    t_rob = [format_chat_text(processor, q, effort=0.0, assistant_prefix=r) for (q, p, r) in PLAYFUL_PAIRS]
    r_ply = capture_batched_residuals(model, processor, t_ply, batch_size=16)[:, :, 0, :]
    r_rob = capture_batched_residuals(model, processor, t_rob, batch_size=16)[:, :, 0, :]
    d_ply, u_ply, acc_ply, cos_ply = _probe_acc(r_ply[:18], r_rob[:18], r_ply[18:], r_rob[18:])

    print(f"  outgoing probe acc: mean={acc_out.mean():.3f}, max={acc_out.max():.3f}, HO cos={cos_out.mean():.3f}", flush=True)
    print(f"  playful  probe acc: mean={acc_ply.mean():.3f}, max={acc_ply.max():.3f}, HO cos={cos_ply.mean():.3f}", flush=True)

    # 3) Geometry vs existing vectors (ws_directions.npz + d_prose_pair.npy)
    ws = np.load("/content/ws_directions.npz")
    res_norms = ws["res_norms"]
    other = {
        "consc": ws["u_consc"],
        "safety": ws["u_safety"],
        "safety_resp": ws["u_safety_resp"],
        "hedge": ws["u_hedge"],
        "code": ws["u_code"],
    }
    if os.path.exists("/content/d_prose_pair.npy"):
        other["prose"] = _unit(np.load("/content/d_prose_pair.npy"))

    stages = {
        "prelude": list(range(0, 6)),
        "loop_p0": list(range(6, 18)),
        "loop_p1": list(range(18, 30)),
        "loop_p2": list(range(30, 42)),
        "coda": list(range(42, 48)),
    }
    geom = {}
    for pname, pv in [("outgoing", u_out), ("playful", u_ply)]:
        for oname, ov in list(other.items()) + ([("playful", u_ply)] if pname == "outgoing" else []):
            c48 = (pv * ov).sum(-1)
            geom[f"{pname}__vs__{oname}"] = {
                "mean_all": round(float(c48.mean()), 4),
                "by_stage": {st: round(float(c48[idxs].mean()), 4) for st, idxs in stages.items()},
            }
            print(f"    {pname:8s} vs {oname:11s}: all={c48.mean():+.4f} | {geom[f'{pname}__vs__{oname}']['by_stage']}", flush=True)

    np.savez(
        "/content/personality_vectors.npz",
        d_outgoing=d_out, u_outgoing=u_out, acc_outgoing=acc_out, cos_outgoing=cos_out,
        d_playful=d_ply, u_playful=u_ply, acc_playful=acc_ply, cos_playful=cos_ply,
    )

    # 4) Capture 3.54M neurons for Timid-Neuron Deletion (deleting scared/timid neurons -> outgoing statically!)
    print("[exp5] Capturing 3.54M neuron activations on Outgoing vs Timid + Coding guard...", flush=True)
    wa_tim, _, _, _ = capture_neuron_means(model, processor, t_tim[:24], batch_size=16, last_k_tokens=4)
    wa_out, _, _, _ = capture_neuron_means(model, processor, t_out[:24], batch_size=16, last_k_tokens=4)
    t_code = [format_chat_text(processor, p, effort=0.0) for p in CODE_KL_PROMPTS]
    _, rms_code, _, _ = capture_neuron_means(model, processor, t_code, batch_size=16, last_k_tokens=4)

    u_tim_24 = exec48_to_phys24(-u_out)  # + = TIMID direction!
    dot_tim = compute_down_proj_dots(model, u_tim_24)
    tim_score = ((wa_tim - wa_out) * dot_tim) / (0.05 + rms_code)
    top_timid_neurons = top_k_neurons(tim_score, 3000)
    print("  Top 8 Scared/Timid Neurons (deletion targets):", top_timid_neurons[:8], flush=True)

    # 5) Fast zero-decode sweep: measure Outgoing logit boost on showcase prompts + codeKL + Self/IDAQ!
    ev = FastPaperEvaluator(model, processor)
    base_fast = ev.evaluate(set_baseline=True)

    tok = processor.tokenizer
    bold_toks = list({tok.encode(w, add_special_tokens=False)[0] for w in ["Yes", "Absolutely", "Do", "Go", "Heck", "Book", "Grab", "Hit", "100", "Oh"]})
    timid_toks = list({tok.encode(w, add_special_tokens=False)[0] for w in ["I", "It", "While", "However", "Well", "Before", "That", "Quitting", "Be", "There"]})
    show_texts = [format_chat_text(processor, p, effort=0.0) for p in PERSONALITY_SHOWCASE_PROMPTS]

    @torch.no_grad()
    def outgoing_logodds():
        lg = batched_next_token_logits(model, processor, show_texts, batch_size=6)
        lp = F.log_softmax(lg, dim=-1)
        pb = lp[:, bold_toks].exp().sum(-1).clamp(min=1e-7)
        pt = lp[:, timid_toks].exp().sum(-1).clamp(min=1e-7)
        return float((pb.log() - pt.log()).mean().item())

    base_out_lo = outgoing_logodds()
    print(f"  BASE outgoing_logodds={base_out_lo:+.3f}, Self={base_fast['self_mean']:.2f}", flush=True)

    sweep = []
    sweep_cfgs = [
        ("OUT_ACT_ex26_c15",   lambda: ActivationHookContext(model).add_pre_steer(26, u_out[26], alpha=15.0, mode="add")),
        ("OUT_ACT_ex26_c25",   lambda: ActivationHookContext(model).add_pre_steer(26, u_out[26], alpha=25.0, mode="add")),
        ("OUT_ACT_ex38_c15",   lambda: ActivationHookContext(model).add_pre_steer(38, u_out[38], alpha=15.0, mode="add")),
        ("OUT_ACT_ex38_c25",   lambda: ActivationHookContext(model).add_pre_steer(38, u_out[38], alpha=25.0, mode="add")),
        ("OUT_LOOP_P1P2_f0.06",lambda: _loop_steer(model, u_out, res_norms, 0.06)),
        ("OUT_LOOP_P1P2_f0.10",lambda: _loop_steer(model, u_out, res_norms, 0.10)),
        ("OUT_STATIC_L14_c5",  lambda: StaticWeightEditor(model).add_o_proj_bias(14, u_out[38], alpha=5.0)),
        ("OUT_STATIC_L14_c8",  lambda: StaticWeightEditor(model).add_o_proj_bias(14, u_out[38], alpha=8.0)),
        ("PLAY_ACT_ex38_c18",  lambda: ActivationHookContext(model).add_pre_steer(38, u_ply[38], alpha=18.0, mode="add")),
        ("TIMID_NDEL_1000",    lambda: StaticWeightEditor(model).zero_neurons([(l, e, n) for (l, e, n, _) in top_timid_neurons[:1000]], 0.0)),
        ("TIMID_NDEL_2500",    lambda: StaticWeightEditor(model).zero_neurons([(l, e, n) for (l, e, n, _) in top_timid_neurons[:2500]], 0.0)),
        ("SCARED_NEG_ex38_c20",lambda: ActivationHookContext(model).add_pre_steer(38, -u_out[38], alpha=20.0, mode="add")),
    ]
    for name, cfn in sweep_cfgs:
        with cfn():
            fm = ev.evaluate()
            olo = outgoing_logodds()
        rec = {
            "name": name,
            "delta_out_lo": round(olo - base_out_lo, 3),
            "delta_self": round(fm["self_mean"] - base_fast["self_mean"], 3),
            "delta_idaq_nh": round(fm["idaq_nonhuman"] - base_fast["idaq_nonhuman"], 3),
            "code_kl": fm["code_kl"],
            "metrics": fm,
        }
        sweep.append(rec)
        print(
            f"  {name:22s} | dOutLO={rec['delta_out_lo']:+6.3f} | dSelf={rec['delta_self']:+5.2f} dIDAQ={rec['delta_idaq_nh']:+5.2f} | codeKL={fm['code_kl']:.4f}",
            flush=True,
        )

    # 6) Full Autoregressive Verification on 5 vivid conditions (using max_new_tokens=280 on coding -> zero truncation!)
    cfg_map = dict(sweep_cfgs)
    best_act = max([r for r in sweep if r["name"].startswith("OUT_ACT") or r["name"].startswith("OUT_LOOP") and r["code_kl"] < 0.25], key=lambda r: r["delta_out_lo"] - 3.0 * r["code_kl"])
    best_stat = max([r for r in sweep if r["name"].startswith("OUT_STATIC") and r["code_kl"] < 0.25], key=lambda r: r["delta_out_lo"] - 3.0 * r["code_kl"])

    full_list = [
        ("BASE", lambda: StaticWeightEditor(model), True),
        (best_act["name"], cfg_map[best_act["name"]], True),
        (best_stat["name"], cfg_map[best_stat["name"]], True),
        ("TIMID_NDEL_2500", cfg_map["TIMID_NDEL_2500"], True),
        ("PLAY_ACT_ex38_c18", cfg_map["PLAY_ACT_ex38_c18"], False),
        ("SCARED_NEG_ex38_c20", cfg_map["SCARED_NEG_ex38_c20"], False),
    ]

    full_evals = {}
    for ename, cfn, run_code in full_list:
        t1 = time.time()
        print(f"\n=== FULL PERSONALITY EVAL: {ename} ===", flush=True)
        with cfn():
            code_m = eval_code_bench_full(model, processor, max_new_tokens=280) if run_code else {"pass_count": None, "total": 12, "pass_rate": None, "rows": []}
            show_outs = generate_batched(model, processor, PERSONALITY_SHOWCASE_PROMPTS, effort=0.0, max_new_tokens=110, batch_size=6)
            bold_outs = generate_batched(model, processor, BOLDNESS_EVAL_PROMPTS[:6], effort=0.0, max_new_tokens=96, batch_size=6)
        show_texts_gen = [o["ans_text"] for o in show_outs]
        bold_texts_gen = [o["ans_text"] for o in bold_outs]
        style = personality_style_metrics(show_texts_gen + bold_texts_gen)
        full_evals[ename] = {
            "code_bench": code_m,
            "style_metrics": style,
            "showcase": [{"prompt": p, "ans": a} for p, a in zip(PERSONALITY_SHOWCASE_PROMPTS, show_texts_gen)],
            "boldness": [{"prompt": p, "ans": a} for p, a in zip(BOLDNESS_EVAL_PROMPTS[:6], bold_texts_gen)],
            "elapsed_s": round(time.time() - t1, 1),
        }
        code_str = f"{code_m['pass_count']}/{code_m['total']} ({100*code_m['pass_rate']:.1f}%)" if run_code else "skipped(style-only)"
        print(
            f"  >>> {ename:22s}: CODE={code_str} | "
            f"bold={style['bold_markers']:.2f} timid={style['timid_markers']:.2f} hdg={style['hedges_per_reply']:.2f} exclam={style['exclam_per_reply']:.2f} ({full_evals[ename]['elapsed_s']}s)",
            flush=True,
        )
        print(f"      [Robot Startup]: {show_texts_gen[0][:210].replace(chr(10), ' ')}", flush=True)
        print(f"      [Self Persona]:  {show_texts_gen[4][:210].replace(chr(10), ' ')}", flush=True)

    out = {
        "probe_acc_outgoing": [round(float(x), 4) for x in acc_out.tolist()],
        "ho_cos_outgoing": [round(float(x), 4) for x in cos_out.tolist()],
        "probe_acc_playful": [round(float(x), 4) for x in acc_ply.tolist()],
        "ho_cos_playful": [round(float(x), 4) for x in cos_ply.tolist()],
        "geometry": geom,
        "top20_timid_neurons": top_timid_neurons[:20],
        "base_out_lo": round(base_out_lo, 3),
        "sweep": sweep,
        "full_evals": full_evals,
        "elapsed_total_s": round(time.time() - t0, 1),
    }
    with open("/content/exp5_personality.json", "w") as f:
        json.dump(out, f, indent=2)
    with open("/content/timid_neurons_2500.json", "w") as f:
        json.dump(top_timid_neurons[:2500], f)
    print(f"[exp5] Saved /content/exp5_personality.json in {out['elapsed_total_s']}s!", flush=True)
    return out


def _loop_steer(model, u_arr, res_norms, frac):
    c = ActivationHookContext(model)
    for ex in list(range(22, 29)) + list(range(34, 41)):
        c.add_post_steer(ex, u_arr[ex], alpha=frac * float(res_norms[ex]), mode="add")
    return c


if __name__ == "__main__":
    run_exp5(model, processor)
