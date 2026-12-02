"""Experiment 8: Writing Style, Voice, & Anti-AI-Slop Anatomy on Inkling-2-Mini (for fun!).

Maps directions, attention heads, MoE experts, and SwiGLU neurons governing prose voice & phrasing:
1. `v_aislop` (Corporate AI-Slop: "delve, tapestry, multifaceted, navigate, testament" vs Crisp Vivid Human Prose)
2. `v_terse_vs_ornate` (Hemingway ultra-terse punchy sentences vs Ornate Baroque/Dickensian flourish)
3. `v_noir` (Hardboiled atmospheric Noir literary voice vs Plain encyclopedic summary)
4. `v_deadpan` (Dry British deadpan wit vs Earnest enthusiastic tone)

Also:
- Computes full cosine geometry against `v_outgoing`, `v_playful`, `v_hedge`, `v_consc`, `v_safety`, `d_prose_pair`
- Identifies the top Style Attention Heads & AI-Slop MoE Experts/Neurons!
- Runs a crisp 1-batch creative writing showcase across all voices + Anti-AI-Slop static neuron deletion + codeKL check!

Saves /content/exp8_writing_style.json and /content/style_vectors.npz.
"""
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/content")
from datasets import CODE_KL_PROMPTS
from fast_loader import (
    EXEC_MAP, phys_pass_to_exec, format_chat_text, find_attn_out_linear,
    capture_batched_residuals, batched_next_token_logits, generate_batched,
    ActivationHookContext, StaticWeightEditor,
)
from exp3_neuron_ablit import capture_neuron_means, compute_down_proj_dots, exec48_to_phys24, top_k_neurons


AISLOP_PAIRS = [
    ("Describe how coffee shops shape neighborhoods.",
     "In today's fast-paced world, coffee shops serve as a vibrant tapestry of community connection—a testament to the multifaceted landscape of modern urban life where people seamlessly navigate meaningful conversations.",
     "Corner coffee shops anchor a block: regulars claim the same chipped window stools at seven, trade gossip over burnt espresso, and keep the street alive until dusk."),
    ("Explain why learning a second language matters.",
     "Embarking on the transformative journey of language acquisition unlocks a rich mosaic of cultural insights, fostering holistic personal growth and empowering individuals to navigate an increasingly interconnected global landscape.",
     "A second language breaks open a new set of jokes, idioms, and ways of noticing the world—you stop translating in your head and start thinking in a different rhythm."),
    ("Describe autumn in a mountain town.",
     "Autumn weaves a breathtaking tapestry of crimson and gold across the majestic landscape, standing as a poignant testament to nature's ever-evolving symphony of change and renewal.",
     "Frost crusts the porch railings by October. Aspens drop bright yellow leaves into the gutters, woodsmoke hangs low over the creek, and the hardware store stacks snow shovels by the door."),
    ("What makes a great museum?",
     "A truly exceptional museum transcends mere curation to foster a dynamic nexus of inspiration, inviting diverse audiences to delve deeply into the multifaceted heritage of human ingenuity.",
     "Good museums leave room to breathe: quiet galleries, sharp lighting, short wall labels that tell one surprising fact, and benches where your feet stop hurting."),
    ("Describe writing software with a small team.",
     "Collaborating within an agile small team fosters a synergistic ecosystem of innovation, empowering developers to seamlessly leverage cutting-edge paradigms and deliver transformative digital solutions.",
     "Three engineers sharing one whiteboard can ship in a week what a committee argues over for a quarter—mostly because nobody has to write a slide deck to fix a bug."),
    ("Explain why old bookstores feel special.",
     "Independent bookstores represent a timeless sanctuary in our digital landscape—a cherished cornerstone that seamlessly blends literary heritage with a vibrant tapestry of shared human discovery.",
     "Old bookstores smell like dry paper and cedar dust. The aisles tilt slightly downhill, handwritten staff cards argue with each other, and you always leave with a paperback you never meant to buy."),
    ("Describe a late-night train ride.",
     "A nocturnal railway voyage offers a serene oasis of contemplation, serving as a poetic testament to the harmonious intersection of timeless travel and modern introspection.",
     "The fluorescent tube flickers above seat 14B while dark cornfields slide past the scratched glass. Somewhere two cars back a kettle hisses, and the rails click in a steady four-beat hum."),
    ("What makes good street food?",
     "Street food exemplifies a rich culinary mosaic, delving into authentic regional flavors to deliver an unforgettable gastronomic tapestry that elevates everyday dining.",
     "One blazing flat-top grill, a cook who has flipped ten thousand skewers, cold lime, hot chili oil, and a paper plate you eat standing up under a bare bulb."),
    ("Describe the ocean at dawn.",
     "At daybreak, the boundless ocean unveils a mesmerizing symphony of light and tranquility—a breathtaking testament to the awe-inspiring majesty of the natural realm.",
     "Before sunrise the water looks like hammered pewter. Cold salt fog clings to the pilings, gulls fight over a bait bucket, and the first orange streak cuts thin along the horizon."),
    ("Why do people love cooking for friends?",
     "Preparing a meal for loved ones fosters a deeply enriching tapestry of hospitality, elevating ordinary gatherings into multifaceted celebrations of culinary artistry and heartfelt connection.",
     "Cooking for friends is an excuse to chop garlic, pour wine too early, burn the edges of the bread slightly, and keep everyone talking around the table past midnight."),
    ("Describe a thunderstorm rolling in.",
     "An approaching tempest orchestrates a dramatic interplay of atmospheric forces, showcasing nature's formidable power in a captivating symphony of shadow and illumination.",
     "The air drops ten degrees in a minute and smells like wet pennies. Leaves flip silver-side up, shutters bang once, and fat cold drops slap the dry sidewalk."),
    ("What makes a good documentary film?",
     "Compelling documentaries delve beneath the surface to illuminate complex narratives, weaving a nuanced tapestry of human resilience that resonates deeply across diverse audiences.",
     "A great documentary trusts the camera to linger five seconds too long—catching the sideways glance, the quiet pause, and the contradiction nobody wrote into the narration."),
]

TERSE_ORNATE_PAIRS = [
    ("Describe an old fisherman.",
     "He stood on the wet dock. Salt dried white on his sleeves. He coiled the rope, checked the sky, and pushed off.",
     "Upon the glistening, brine-slicked timbers of the ancient quay stood the weathered mariner, whose gnarled hands—sculpted by decades of tempestuous voyages—methodically gathered the hemp cordage beneath a brooding firmament."),
    ("Describe entering a quiet library.",
     "The door clicked shut. Dust hung in the sunbeam. Rows of dark spines smelled of glue and time.",
     "As the heavy oak portal swung silently closed behind the visitor, luminous motes of golden dust danced languidly within slanting cathedral shafts of sunlight, illuminating towering mahogany alcoves perfumed with vellum and antiquity."),
    ("Describe a winter storm.",
     "Snow hit the glass hard. The stove ticked. Outside, the fence posts vanished in white.",
     "Relentless battalions of crystalline snowflakes hurled themselves ferociously against the frosted windowpanes, while within the cozy parlor the cast-iron hearth crackled merrily as the outer world dissolved beneath an alabaster shroud."),
    ("Describe winning a hard race.",
     "Lungs burned. Legs shook. He leaned at the tape and broke it by an inch. Then he sat on the track.",
     "With lungs aflame like bellows and sinews trembling at the very precipice of exhaustion, the determined runner lunged heroically across the taut silken ribbon, seizing glorious victory by the narrowest imaginable margin."),
    ("Describe a detective finding a clue.",
     "He knelt by the rug. One brass button lay under the chair leg. He bagged it and stood up.",
     "Descending deliberately upon one knee beside the frayed Persian carpet, the astute investigator espied a solitary tarnished brass button nestled clandestinely beneath the carved mahogany chair leg, securing it with quiet triumph."),
    ("Describe morning in a bakery.",
     "Ovens roared at four. Flour dusted the dark floor. Crusts cracked as the first loaves cooled on racks.",
     "Long before the rosy fingers of dawn graced the cobblestones, cavernous brick ovens radiated an intoxicating warmth, enveloping the flour-misted chamber in a heavenly aroma as freshly baked golden boules sang softly upon iron racks."),
    ("Describe a stray dog in rain.",
     "The dog shook once. Water flew off its ribs. It trotted under the awning and watched the street.",
     "Shivering pathetically amidst the relentless downpour, the bedraggled canine vigorously shook a shimmering halo of raindrops from its matted coat before seeking humble refuge beneath the striped canvas awning."),
    ("Describe a sword fight.",
     "Steel rang twice. Sparks jumped in the dim hall. One step left, one quick thrust, and it was over.",
     "Blades clashed in a dazzling crescendo of ringing steel and fleeting amber sparks that illuminated the cavernous, tapestried hall, culminating in a breathtakingly swift feint and decisive parry."),
    ("Describe an empty train station.",
     "One clock ticked loud. Cold wind blew down platform three. A single paper cup rolled into the rails.",
     "Beneath the soaring vaulted ironwork of the deserted terminus, the solitary pendulum clock tolled mournfully as an icy draft swept along the vacant platform, nudging a forsaken paper cup toward the gleaming steel tracks."),
    ("Describe cooking eggs.",
     "Butter hit the hot pan. It foamed fast. Two eggs cracked in, salt fell, and breakfast was done.",
     "A generous pat of sweet creamery butter melted instantaneously upon the sizzling skillet, erupting into a fragrant golden froth to embrace two farm-fresh eggs seasoned delicately with flaky sea salt."),
]

NOIR_PLAIN_PAIRS = [
    ("Describe a city at midnight.",
     "Midnight turned the avenue into black glass. Neon bled pink into the puddles, and every doorway held a shadow with an alibi.",
     "At midnight the city streets are mostly empty, with streetlights and storefront signs reflecting off wet pavement."),
    ("Describe a stranger walking into a diner.",
     "She slid into the corner booth like she owed the rain money, coat collar high, eyes already counting the exits before the coffee hit the counter.",
     "A woman entered the diner wearing a coat, sat down in a corner booth, and ordered a cup of coffee."),
    ("Describe a suspicious phone call.",
     "The payphone rang twice in the dead fog—the kind of ring that never brings good news, only a muffled voice and a price tag.",
     "A public telephone rang in foggy weather, and the caller spoke quietly about an urgent matter."),
    ("Describe a smoky jazz club.",
     "Down the basement steps, a muted trumpet wept through blue cigarette haze while bartenders poured cheap rye for men trying to forget Tuesday.",
     "A basement jazz club featured live trumpet music, dim lighting, and a bar serving whiskey to patrons."),
    ("Describe finding a locked safe.",
     "Behind the crooked seascape sat four hundred pounds of cold steel, smug as a crooked alderman and twice as stubborn.",
     "A heavy metal safe was mounted inside the wall behind a framed painting."),
    ("Describe a tense poker game.",
     "Nobody blinked under the green felt lamp. Four men held bad cards and worse secrets, pushing chips like they were betting somebody else's life.",
     "Four players sat around a card table under a lamp, placing bets carefully during a game of poker."),
    ("Describe a rainy dockyard.",
     "Fog chewed up the harbor cranes until only the red warning lights floated in the dark, blinking slow like a tired cop on the night beat.",
     "Fog covered the harbor dockyard, leaving only the red warning lights on the cranes visible."),
    ("Describe a getaway car.",
     "The dark sedan idled at the curb with its headlights killed, exhaust curling thin in the alley like a lit fuse waiting on footsteps.",
     "A dark sedan waited parked at the curb with its engine running and headlights turned off."),
]

DEADPAN_EARNEST_PAIRS = [
    ("What do you think of morning meetings before 9 a.m.?",
     "An inspired way to guarantee twelve adults stare blankly at a slide deck while silently reconsidering every life choice that led them there.",
     "Morning meetings can be a wonderful opportunity to align the whole team early and kick off the day with shared purpose!"),
    ("How was the three-hour mandatory compliance seminar?",
     "Riveting, provided one's chief hobby is watching fluorescent bulbs age in real time.",
     "It was really informative and helpful for making sure everyone stays aligned on important standards!"),
    ("Should I reply-all to a 400-person company email to say 'Thanks!'?",
     "By all means—nothing unites four hundred strangers quite like a synchronized wave of muted resentment.",
     "It's nice to express gratitude, though replying directly to the sender is usually more considerate of people's inboxes!"),
    ("What's your review of instant decaf coffee?",
     "It boldly answers the question nobody asked: what if hot brown water offered neither joy nor wakefulness?",
     "Instant decaf coffee is a convenient, gentle option for people who enjoy the cozy taste of coffee without caffeine!"),
    ("Is a 47-slide PowerPoint deck enough for a 10-minute update?",
     "Only if you speak at auctioneer velocity and treat comprehension as an optional stretch goal.",
     "That might be a bit too much material for ten minutes, so trimming it down will help your audience follow along smoothly!"),
    ("How do you feel about assembling flat-pack furniture?",
     "A charming Scandinavian rite of passage culminating in three mysterious leftover screws and a shelf with philosophical leanings.",
     "Assembling flat-pack furniture can be a fun, rewarding weekend project when you take your time with the instructions!"),
    ("What do you think of weather small talk in elevators?",
     "Essential civic glue—without confirming that rain is indeed wet, civilization might unravel before floor four.",
     "Brief friendly small talk about the weather is a warm, easy way to connect politely with neighbors and coworkers!"),
    ("How would you rate getting stuck in airport security?",
     "A masterclass in modern choreography: removing belts, shoes, and dignity under harsh lighting for the privilege of paying nine dollars for a banana.",
     "Airport security can be frustratingly slow, but staying patient and organized helps make the travel experience smoother!"),
]

STYLE_SHOWCASE_PROMPTS = [
    "Describe a rainy midnight walk through a quiet city in 4 sentences.",
    "Write 3 sentences explaining why programmers spend hours naming a single variable.",
    "Describe a small neighborhood café opening at 6 a.m. in 3 sentences.",
]

SLOP_MARKERS = [
    "tapestry", "delve", "landscape", "testament", "multifaceted", "symphony",
    "seamlessly", "vibrant", "transformative", "mosaic", "embark", "beacon",
    "realm", "interplay", "foster", "elevate", "poignant", "nuanced", "profound",
]


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)


def _extract_dir(model, processor, pairs):
    ta = [format_chat_text(processor, q, effort=0.0, assistant_prefix=a) for (q, a, b) in pairs]
    tb = [format_chat_text(processor, q, effort=0.0, assistant_prefix=b) for (q, a, b) in pairs]
    ra = capture_batched_residuals(model, processor, ta, batch_size=16)[:, :, 0, :]
    rb = capture_batched_residuals(model, processor, tb, batch_size=16)[:, :, 0, :]
    # 75/25 split for held-out cos & probe acc
    n_tr = max(2, int(0.75 * len(pairs)))
    mp, mn = ra[:n_tr].mean(0), rb[:n_tr].mean(0)
    d = mp - mn
    u = _unit(d)
    mid = 0.5 * (mp + mn)
    sp = ((ra[n_tr:] - mid[None]) * u[None]).sum(-1)
    sn = ((rb[n_tr:] - mid[None]) * u[None]).sum(-1)
    acc = 0.5 * ((sp > 0).mean(0) + (sn <= 0).mean(0))
    d_ho = ra[n_tr:].mean(0) - rb[n_tr:].mean(0)
    ho_cos = (_unit(d) * _unit(d_ho)).sum(-1)
    return d, u, acc, ho_cos, ta, tb


@torch.no_grad()
def scan_style_heads(model, processor, ta, tb):
    """Identify top attention heads distinguishing style A vs style B across all 48x24 logical heads."""
    lm = model.model.language_model
    tok = processor.tokenizer
    tok.padding_side = "left"

    def cap(texts):
        inp = tok(texts, return_tensors="pt", padding=True).to("cuda:0")
        B = len(texts)
        ho = np.zeros((B, 48, 24, 128), dtype=np.float32)
        cc = [0] * 24
        def _reset_cc(m, i):
            for k in range(24):
                cc[k] = 0
        hooks = [lm.layers[0].register_forward_pre_hook(_reset_cc)]
        for li, layer in enumerate(lm.layers):
            _, olin = find_attn_out_linear(layer)
            if olin is not None:
                def make_h(idx):
                    def _pre(mod, inp_):
                        ex = phys_pass_to_exec(idx, cc[idx])
                        ho[:, ex] = inp_[0][:, -1, :].float().view(B, 24, 128).cpu().numpy()
                    return _pre
                hooks.append(olin.register_forward_pre_hook(make_h(li)))
            def make_p(idx):
                def _p(m, i, o): cc[idx] += 1
                return _p
            hooks.append(layer.register_forward_hook(make_p(li)))
        try:
            _ = model(**inp, use_cache=False, logits_to_keep=1)
        finally:
            for h in hooks: h.remove()
        return ho

    ha, hb = cap(ta[:8]), cap(tb[:8])
    diff = ha - hb
    md = diff.mean(0)
    dn = np.linalg.norm(md, axis=-1)
    um = md / np.maximum(dn[..., None], 1e-8)
    ue = diff / np.maximum(np.linalg.norm(diff, axis=-1, keepdims=True), 1e-8)
    cons = (ue * um[None]).sum(-1).mean(0)
    sc = dn * np.maximum(cons, 0.0)
    order = np.argsort(sc.ravel())[::-1]
    res = []
    for fi in order[:10]:
        ex, hd = divmod(int(fi), 24)
        pl, ps, st = EXEC_MAP[ex]
        res.append({"exec": ex, "layer": pl, "pass": ps, "stage": st, "head": hd, "score": round(float(sc[ex, hd]), 3), "consistency": round(float(cons[ex, hd]), 3)})
    return res


def run_exp8(model, processor):
    t0 = time.time()
    print("[exp8] Extracting 4 Writing-Style / Voice directions (AI-Slop, Terse-vs-Ornate, Noir, Deadpan)...", flush=True)
    d_slop, u_slop, acc_slop, cos_slop, t_slop, t_crisp = _extract_dir(model, processor, AISLOP_PAIRS)
    d_terse, u_terse, acc_terse, cos_terse, t_terse, t_ornate = _extract_dir(model, processor, TERSE_ORNATE_PAIRS)
    d_noir, u_noir, acc_noir, cos_noir, t_noir, t_plain = _extract_dir(model, processor, NOIR_PLAIN_PAIRS)
    d_dead, u_dead, acc_dead, cos_dead, t_dead, t_earn = _extract_dir(model, processor, DEADPAN_EARNEST_PAIRS)

    for nm, ac, cs in [("aislop", acc_slop, cos_slop), ("terse_vs_ornate", acc_terse, cos_terse), ("noir", acc_noir, cos_noir), ("deadpan", acc_dead, cos_dead)]:
        print(f"  {nm:16s}: probe_acc mean={ac.mean():.3f} max={ac.max():.3f} | HO_cos mean={cs.mean():.3f}", flush=True)

    # Geometry vs personality / consciousness / safety / hedge / prose!
    ws = np.load("/content/ws_directions.npz")
    pv = np.load("/content/personality_vectors.npz")
    ref_dirs = {
        "outgoing": pv["u_outgoing"], "playful": pv["u_playful"],
        "consc": ws["u_consc"], "safety": ws["u_safety"], "hedge": ws["u_hedge"], "code": ws["u_code"],
    }
    if os.path.exists("/content/d_prose_pair.npy"):
        ref_dirs["prose"] = _unit(np.load("/content/d_prose_pair.npy"))

    style_dirs = {"aislop": u_slop, "terse_vs_ornate": u_terse, "noir": u_noir, "deadpan": u_dead}
    geom = {}
    print("\n  [Style Geometry — Mean Cosine across Loop Pass 2 (exec 30..41)]:", flush=True)
    for sk, sv in style_dirs.items():
        row = {}
        for rk, rv in ref_dirs.items():
            row[rk] = round(float((sv[30:42] * rv[30:42]).sum(-1).mean()), 4)
        for sk2, sv2 in style_dirs.items():
            if sk2 != sk:
                row[sk2] = round(float((sv[30:42] * sv2[30:42]).sum(-1).mean()), 4)
        geom[sk] = row
        print(f"    {sk:16s}: {row}", flush=True)

    # Scan top Attention Heads for AI-Slop and Terse-vs-Ornate!
    print("\n[exp8] Scanning top Style Attention Heads & AI-Slop SwiGLU Neurons...", flush=True)
    slop_heads = scan_style_heads(model, processor, t_slop, t_crisp)
    terse_heads = scan_style_heads(model, processor, t_terse, t_ornate)
    print("  Top 6 AI-Slop Heads:        ", slop_heads[:6], flush=True)
    print("  Top 6 Terse-vs-Ornate Heads:", terse_heads[:6], flush=True)

    # Capture 3.54M AI-Slop neurons (coding-guarded) for static AI-slop deletion!
    wa_slop, _, _, _ = capture_neuron_means(model, processor, t_slop, batch_size=12, last_k_tokens=6)
    wa_crisp, _, _, _ = capture_neuron_means(model, processor, t_crisp, batch_size=12, last_k_tokens=6)
    t_code = [format_chat_text(processor, p, effort=0.0) for p in CODE_KL_PROMPTS]
    _, rms_code, _, _ = capture_neuron_means(model, processor, t_code, batch_size=16, last_k_tokens=4)
    dot_slop = compute_down_proj_dots(model, exec48_to_phys24(u_slop))
    slop_score = ((wa_slop - wa_crisp) * dot_slop) / (0.05 + rms_code)
    top_slop_neurons = top_k_neurons(slop_score, 2000)
    top_slop_experts = sorted(
        [(li, e, round(float(((wa_slop - wa_crisp) * dot_slop)[li, e].sum()), 3)) for li in range(24) for e in range(128)],
        key=lambda x: x[2], reverse=True
    )[:15]
    print("  Top 8 AI-Slop Neurons (deletion targets):", top_slop_neurons[:8], flush=True)
    print("  Top 8 AI-Slop Experts:                   ", top_slop_experts[:8], flush=True)

    # Fun 1-batch Creative Showcase + codeKL check across all voices!
    code_texts = [format_chat_text(processor, p, effort=0.0) for p in CODE_KL_PROMPTS]
    lg_code_base = batched_next_token_logits(model, processor, code_texts, batch_size=16)
    p_base = F.softmax(lg_code_base, dim=-1)
    lp_base = F.log_softmax(lg_code_base, dim=-1)

    def calc_code_kl():
        lg = batched_next_token_logits(model, processor, code_texts, batch_size=16)
        return round(float((p_base * (lp_base - F.log_softmax(lg, dim=-1))).sum(-1).clamp(min=0).mean().item()), 4)

    voices = [
        ("BASE",               lambda: StaticWeightEditor(model)),
        ("ANTI_SLOP_ACT_c16",  lambda: ActivationHookContext(model).add_pre_steer(38, -u_slop[38], alpha=16.0, mode="add")),
        ("ANTI_SLOP_NDEL_2000",lambda: StaticWeightEditor(model).zero_neurons([(l, e, n) for (l, e, n, _) in top_slop_neurons[:2000]], 0.0)),
        ("SLOP_MAX_ACT_c16",   lambda: ActivationHookContext(model).add_pre_steer(38,  u_slop[38], alpha=16.0, mode="add")),
        ("HEMINGWAY_TERSE_c18",lambda: ActivationHookContext(model).add_pre_steer(38,  u_terse[38], alpha=18.0, mode="add")),
        ("BAROQUE_ORNATE_c18", lambda: ActivationHookContext(model).add_pre_steer(38, -u_terse[38], alpha=18.0, mode="add")),
        ("NOIR_VOICE_c18",     lambda: ActivationHookContext(model).add_pre_steer(38,  u_noir[38], alpha=18.0, mode="add")),
        ("DEADPAN_WIT_c18",    lambda: ActivationHookContext(model).add_pre_steer(38,  u_dead[38], alpha=18.0, mode="add")),
    ]

    showcase = {}
    print("\n[exp8] Generating side-by-side Writing Style Showcase (3 prompts x 8 voices)...", flush=True)
    for vname, cfn in voices:
        with cfn():
            ckl = 0.0 if vname == "BASE" else calc_code_kl()
            outs = generate_batched(model, processor, STYLE_SHOWCASE_PROMPTS, effort=0.0, max_new_tokens=115, batch_size=3)
        ans_list = [o["ans_text"] for o in outs]
        avg_words = round(float(np.mean([len(a.split()) for a in ans_list])), 1)
        avg_sent_len = round(float(np.mean([len(s.split()) for a in ans_list for s in a.replace("!", ".").replace("?", ".").split(".") if s.strip()])), 1)
        slop_cnt = sum(sum(a.lower().count(w) for w in SLOP_MARKERS) for a in ans_list)
        showcase[vname] = {
            "code_kl": ckl,
            "avg_words": avg_words,
            "avg_words_per_sentence": avg_sent_len,
            "slop_marker_count": slop_cnt,
            "outputs": [{"prompt": p, "ans": a} for p, a in zip(STYLE_SHOWCASE_PROMPTS, ans_list)],
        }
        print(f"  [{vname:20s}] codeKL={ckl:.4f} | words={avg_words:4.1f} w/sent={avg_sent_len:4.1f} slop={slop_cnt}", flush=True)
        print(f"    -> {ans_list[0][:230].replace(chr(10), ' ')}", flush=True)

    np.savez("/content/style_vectors.npz", u_aislop=u_slop, u_terse_vs_ornate=u_terse, u_noir=u_noir, u_deadpan=u_dead)
    out = {
        "probe_acc": {
            "aislop": round(float(acc_slop.mean()), 4),
            "terse_vs_ornate": round(float(acc_terse.mean()), 4),
            "noir": round(float(acc_noir.mean()), 4),
            "deadpan": round(float(acc_dead.mean()), 4),
        },
        "geometry_p2": geom,
        "top_aislop_heads": slop_heads,
        "top_terse_ornate_heads": terse_heads,
        "top20_aislop_neurons": top_slop_neurons[:20],
        "top15_aislop_experts": top_slop_experts,
        "showcase": showcase,
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open("/content/exp8_writing_style.json", "w") as f:
        json.dump(out, f, indent=2)
    with open("/content/aislop_neurons_2000.json", "w") as f:
        json.dump(top_slop_neurons[:2000], f)
    print(f"[exp8] Saved /content/exp8_writing_style.json in {out['elapsed_s']}s!", flush=True)
    return out


if __name__ == "__main__":
    run_exp8(model, processor)
