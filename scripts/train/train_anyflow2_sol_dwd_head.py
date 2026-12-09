#!/usr/bin/env python3
"""Vertex AI Trainer: NVIDIA AnyFlow 2.0 (H3-Ref2VA-33B 4-Step) + Joint MiniMaxH3DWDNormOut & SolH3DWDHead.

Zero DiT re-distillation (100% of AnyFlow 2.0's 4-step DTR motion, diversity & Ref2VA fidelity stays untouched!).
Freezes the entire 33B DiT + AnyFlow 2.0 LoRA and trains ONLY the lightweight Zero-VAE pixel head
(`dwd_norm_out` 2 tensors + `dwd_pixel_refiner` 105 tensors, warm-initialized from DWD_Ultraframe.safetensors)
in FP32 master weights against AnyFlow 2.0's own 5B Video VAE decoded ground truth, with:
  1. Per-frame DC luma + quantile calibration (eliminates flat brightness lifts)
  2. Exact 4-neighbor Laplacian variance/std + multi-scale gradient parity (targets ~0.95-1.00x 5B VAE sharpness)
  3. 5B-VAE-margin relative zero-speckle gate (0 ppm speckle while preserving pores/hair)
  4. One-sided 16px patch-grid seam hinge (r16 <= 1.00)
  5. 4f / 17f anti-flicker temporal acceleration lock + pi-H3 1.5 inspired 17f Extend prefix anchor & boundary loss
  6. Native-resolution VGG16 perceptual loss

Exports a drop-in pure-FP16 `AnyFlow2_H3_Ref2VA_SolH3DWDHead_FP16.safetensors` (~680 MiB, 107 tensors),
training curves, fidelity.py before/after metrics, and a 1:1 crop audit board — synced to GCS automatically.
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import pathlib
import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
import torchvision.models as tv_models
from PIL import Image, ImageDraw
from safetensors.torch import load_file, save_file

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Full official 6-section MiniMax H3 Ref2VA Context-IR prompts covering skin pores, noir rain, sakuga,
# dense reflections, foliage, macro metal, desert gradients, deep jazz shadows, storm spray, and alpine snow
TRAINING_PROMPTS: list[tuple[str, str]] = [
    (
        "noir_rain_detective",
        """subject_definitions:
<Subject 1>: A weathered detective in his late 40s with salt-and-pepper stubble, deep crow's-feet around dark eyes, wearing a soaked charcoal wool fedora and a heavy dark gabardine trench coat with water beads along the lapels.

summary:
Moody 35mm neo-noir close-up of a rain-soaked detective speaking calmly in a neon-lit alley at night.

retention_analysis:
Fine skin pores, wet wool fibers, crisp raindrops on hat brim, and sharp warm-amber vs cool-cyan specular reflections stress-test both high-frequency micro-texture and shadow luma calibration.

detailed_description:
[Shot 1] Cinematography inspired by Roger Deakins on ARRI Alexa 65 40mm anamorphic, fluid on-ones 24fps motion, natural fine film grain. Slow steady dolly push-in on <Subject 1> standing beneath pouring night rain in a narrow brick alley lit by warm tungsten doorway spill on screen left and cool cyan neon reflections off wet asphalt behind him. Raindrops fall cleanly across his fedora brim and coat collar as he turns his eyes directly into the lens and speaks evenly: <d>[English] Tell me the truth. Who sent you here tonight?</d>

overall_soundscape:
Steady heavy rain pattering against wet asphalt and wool felt, distant low city traffic hum, crisp grounded diegetic foley.

non_diegetic_music:
Sparse low-register noir cello sustaining a dark brooding interval.""",
    ),
    (
        "portrait_daylight_pores",
        """subject_definitions:
<Subject 1>: A woman in her early 30s with natural freckles across her nose and cheeks, wind-swept chestnut hair with fine stray strands catching sunlight, wearing a textured oatmeal knit sweater.

summary:
Intimate natural-light cinema portrait outdoors on an overcast coastal bluff with subtle hair and eye movement.

retention_analysis:
Natural skin micro-texture, eyelashes, freckles, and knitted wool fibers expose plastic smoothing and DC brightness lifts immediately.

detailed_description:
[Shot 1] Cinematography inspired by Emmanuel Lubezki on 65mm natural daylight lens, 50mm f/2.0, fluid 24fps motion, zero artificial gloss. Gentle handheld close-up tracking <Subject 1> standing on a breezy cliffside overlooking soft slate ocean waves in the out-of-focus background. Cool diffused daylight wraps naturally across her cheekbones as coastal wind lifts fine strands of hair past her jaw; she exhales softly, blinks naturally, and glances toward the horizon with a quiet grounded smile.

overall_soundscape:
Soft coastal breeze rustling knit fabric and hair, distant rolling ocean surf, subtle seagull call far offshore.

non_diegetic_music:
Quiet solo acoustic piano playing sparse warm chords.""",
    ),
    (
        "sakuga_rain_blade",
        """subject_definitions:
<Subject 1>: A lean swordsman in a tattered indigo haori over dark wrapped armor, black hair plastered across his brow, gripping a rain-slicked katana with subtle steel grain along the blade.

summary:
High-FPS modern theatrical anime sakuga shot of a swordsman drawing his blade beneath torrential shrine rain.

retention_analysis:
Crisp dark ink linework, rain streaks, subtle metallic highlights, and dramatic contrast test clean line preservation without speckle or patch seams.

detailed_description:
[Shot 1] High-FPS theatrical anime sakuga inspired by Studio MAPPA and ufotable compositing, fluid on-ones 24fps animation, volumetric lighting. Low-angle arcing camera sweeps smoothly around <Subject 1> standing on wet cedar shrine steps surrounded by stone lanterns glowing warm orange in heavy blue-black rain. Water splashes in sharp rhythmic bursts off his boots and shoulders as he shifts his stance, snaps the katana half-free from its lacquered scabbard with a glint of cold steel, and locks his gaze forward.

overall_soundscape:
Driving monsoon rain hammering wooden eaves and puddles, crisp metallic slide of steel leaving a lacquered sheath.

non_diegetic_music:
Tense taiko percussion pulse layered under soaring orchestral strings.""",
    ),
    (
        "tokyo_neon_crosswalk",
        """subject_definitions:
<Subject 1>: A young courier in a matte olive technical shell jacket carrying a scuffed canvas messenger bag, walking briskly through a crowded rainy intersection.

summary:
Kinetic tracking shot through a dense rain-soaked Tokyo crosswalk filled with neon signage, umbrellas, and wet reflections.

retention_analysis:
Dense background signage, rain droplets, wet asphalt reflections, and high-frequency pedestrian motion test temporal stability across 17-frame boundaries.

detailed_description:
[Shot 1] Cinematography inspired by Greig Fraser on 35mm anamorphic lens, fluid 24fps Steadicam tracking backward ahead of <Subject 1> moving cleanly through a bustling Shibuya-style night crosswalk. Crisp amber headlights, crimson brake reflections, and vertical kanji neon signs shimmer across black puddle-covered pavement while clear umbrellas pass smoothly in foreground and midground parallax layers.

overall_soundscape:
Wet tires hissing on slick pavement, rhythmic footsteps splashing through shallow puddles, muffled pedestrian chatter and crosswalk chime.

non_diegetic_music:
Subtle pulsing analog synth bassline weaving underneath the city ambience.""",
    ),
    (
        "forest_sunbeam_macro",
        """subject_definitions:
<Subject 1>: Ancient moss-covered Douglas fir trunks, delicate damp fern fronds, and floating golden dust motes drifting through shafts of morning sunlight.

summary:
Unhurried gliding camera move through a misty Pacific Northwest old-growth forest at golden hour.

retention_analysis:
Fine pine needles, mossy bark texture, and backlit foliage historically trigger speckle and screen-door artifacts on lightweight decoders.

detailed_description:
[Shot 1] Theatrical 65mm nature cinema, fluid 24fps motorized gimbal glide moving forward between towering damp redwood and Douglas fir trunks. Crisp morning sunbeams slice diagonally through cool mist, illuminating fine spiderwebs, dew-beaded fern leaves, and rich bark ridges in foreground, midground, and deep forest background with natural filmic contrast and deep shadow detail.

overall_soundscape:
Gentle wind sighing high in the canopy, crisp distant thrush song, soft drip of dew onto forest floor moss.

non_diegetic_music:
Warm understated chamber strings holding a calm open fifth.""",
    ),
    (
        "atelier_watchmaker_macro",
        """subject_definitions:
<Subject 1>: A master watchmaker's weathered hands holding brass tweezers over an exposed mechanical tourbillon watch movement resting on a dark walnut bench.

summary:
Macro commercial film shot of precision mechanical watch assembly under warm directional desk light.

retention_analysis:
Micro-gears, brushed steel bevels, sapphire glass reflections, and skin knuckle texture directly challenge high-frequency Laplacian parity with the 5B VAE.

detailed_description:
[Shot 1] Ultra-crisp 100mm macro commercial cinematography inspired by Fincher and Deakins, fluid 24fps slow slider push-in on <Subject 1>. Under a warm tungsten jeweler's lamp against a softly darkened workshop background, fine brass tweezers lower a microscopic ruby-set balance bridge smoothly into gleaming brushed steel gears as tiny dust particles drift across the light cone.

overall_soundscape:
Delicate metallic tick of a mechanical escapement, subtle scrape of brass tweezers against steel, quiet workshop room tone.

non_diegetic_music:
Minimalist plucked cello and soft glass harmonics.""",
    ),
    (
        "desert_rover_dusk",
        """subject_definitions:
<Subject 1>: A dusty matte-titanium exploration rover with six ribbed tires kicking up fine ochre sand across wind-rippled desert dunes.

summary:
Sweeping aerial tracking shot of a rugged rover cresting a sunlit desert ridge at twilight.

retention_analysis:
Fine sand ripples, airborne dust plumes, and smooth twilight sky gradients test both 16px patch-grid flatness and high-frequency sand detail.

detailed_description:
[Shot 1] Cinematography inspired by Greig Fraser on IMAX 65mm wide 28mm lens, fluid 24fps helicopter tracking shot gliding parallel to <Subject 1> as it climbs a sharp ochre sand ridge. Low golden sunset rakes across crisp wind-carved sand ripples while fine backlit dust billows smoothly behind the spinning treads against a deep cobalt twilight sky.

overall_soundscape:
Low electric motor whine, gritty crunch of heavy rubber tires rolling over dry sand, dry desert wind sweeping across the lens.

non_diegetic_music:
Deep resonant brass drone building quietly with restrained percussive pulses.""",
    ),
    (
        "jazz_saxophonist_club",
        """subject_definitions:
<Subject 1>: A jazz saxophonist in a crisp ivory shirt and dark suspenders playing a worn lacquered brass tenor saxophone on a dimly lit brick stage.

summary:
Warm filmic medium close-up inside a smoky basement jazz club with rich shadow depth and brass highlights.

retention_analysis:
Deep blacks, warm practical spotlight falloff, engraved brass speculars, and subtle finger motion directly test shadow luma calibration (no milky +6 lift!).

detailed_description:
[Shot 1] Shot on 35mm Kodak Vision3 500T film stock, 50mm lens, fluid 24fps subtle handheld sway moving around <Subject 1> bathed in a single warm amber overhead spotlight. Deep velvety shadows wrap the brick wall and upright bass player behind him while crisp golden reflections glide along the curved brass bell and pearl key caps as his fingers move expressively across the keys.

overall_soundscape:
Warm breathy tenor saxophone melody echoing naturally in an intimate brick room, brushed snare drums and upright bass groove.

non_diegetic_music:
None; purely diegetic live jazz quartet performance.""",
    ),
    (
        "coastal_lighthouse_storm",
        """subject_definitions:
<Subject 1>: A weathered white-stone coastal lighthouse standing on jagged dark basalt cliffs as massive Atlantic storm waves explode into white sea spray.

summary:
Dramatic wide-to-medium cinematic shot of storm surf crashing violently against a headland lighthouse at dusk.

retention_analysis:
Explosive white foam spray, turbulent dark water, and bright rotating beacon beam stress-test specular highlight stability and 4-frame anti-flicker.

detailed_description:
[Shot 1] Cinematography inspired by Roger Deakins on 35mm wide anamorphic lens, fluid 24fps locked-horizon aerial drift pushing slowly toward <Subject 1>. Heavy slate-grey storm swells slam against black basalt rocks, sending thousands of crisp foaming water droplets upward into the misty gale while the warm lighthouse beam sweeps steadily through low coastal clouds.

overall_soundscape:
Thunderous crashing ocean surf, roaring coastal gale wind, distant low foghorn resonance.

non_diegetic_music:
Brooding orchestral low brass and sweeping cellos.""",
    ),
    (
        "artisan_bakery_steam",
        """subject_definitions:
<Subject 1>: A baker in a flour-dusted linen apron pulling a blistered golden sourdough boule from a dark stone deck oven on a long wooden peel.

summary:
Tactile daylight documentary shot of fresh bread emerging from an artisan bakery oven with rising steam and flour motes.

retention_analysis:
Crispy blistered crust micro-texture, sunlit flour dust, and warm-to-cool kitchen tonal balance test high-frequency fidelity and color accuracy.

detailed_description:
[Shot 1] Cinematography inspired by natural documentary 35mm cinema, 50mm lens, fluid 24fps gentle side-tracking move following <Subject 1>. Warm amber oven glow contrasts with crisp morning window daylight pouring across a flour-dusted oak table as rising steam curls cleanly off the crackled golden crust and fine flour particles float through the sunbeam.

overall_soundscape:
Crisp wooden peel sliding across stone hearth, soft crackle of cooling sourdough crust, quiet morning bakery clatter.

non_diegetic_music:
Light gentle acoustic guitar arpeggio.""",
    ),
    (
        "cyber_server_corridor",
        """subject_definitions:
<Subject 1>: An engineer in a dark utility jacket walking down a brushed-steel industrial server corridor lined with glass cabinets and sharp status LEDs.

summary:
Clean architectural dolly shot down a high-contrast sci-fi server hallway with reflections and sharp linear geometry.

retention_analysis:
Crisp vertical architectural lines, fine mesh grilles, and tiny bright LEDs immediately catch any 16px grid seams or speckle halos.

detailed_description:
[Shot 1] Cinematography inspired by Denis Villeneuve and Roger Deakins on 35mm wide rectilinear lens, fluid 24fps smooth symmetrical dolly push-in behind <Subject 1> walking briskly down a long metallic server corridor. Cool overhead linear light bars reflect cleanly across polished dark concrete floors while rows of fine perforated steel racks and crisp amber/cyan indicator LEDs recede in sharp perspective.

overall_soundscape:
Measured footsteps echoing cleanly on sealed concrete, steady low turbine hum of server cooling fans, subtle electronic relay clicks.

non_diegetic_music:
Minimalist atmospheric synth pad with subtle rhythmic pulse.""",
    ),
    (
        "alpine_skier_powder",
        """subject_definitions:
<Subject 1>: A freeride skier in a matte crimson shell jacket and mirrored goggles carving hard down a steep sunlit alpine snowfield.

summary:
High-speed action tracking shot of a skier throwing a massive plume of sparkling powder snow under crisp blue mountain skies.

retention_analysis:
High-luminance snow highlights, fast kinetic motion, and fine sparkling ice spray test highlight preservation and motion clarity.

detailed_description:
[Shot 1] High-speed 65mm action cinema, 35mm lens, fluid 24fps stabilized tracking shot sweeping alongside <Subject 1> carving an aggressive wide turn down untouched alpine snow. Crisp sunlight casts sharp cobalt shadows across sculpted snow ridges as a dense translucent wave of powder crystals erupts smoothly off the ski edges and hangs briefly against jagged dark mountain peaks.

overall_soundscape:
Sharp rhythmic carve of steel ski edges slicing packed snow, whoosh of airborne powder spray, crisp thin mountain wind.

non_diegetic_music:
Driving cinematic percussion and bright soaring synth chords.""",
    ),
    (
        "dark_velvet_stage_violin",
        """subject_definitions:
<Subject 1>: A concert violinist with dark swept hair in a tailored matte black velvet coat playing an antique varnished spruce violin under a narrow warm stage spotlight.

summary:
Intimate low-key performance close-up on a dark theatre stage highlighting deep shadow gradations, dark hair, and warm rim light on polished wood and strings.

retention_analysis:
Deep velvet blacks, dark hair strands, and subtle low-luma shadow roll-off ruthlessly expose any residual 16px or 32px dark-region patch grid.

detailed_description:
[Shot 1] Cinematography inspired by Bradford Young and Roger Deakins on ARRI Alexa 65, 85mm anamorphic lens, fluid 24fps slow arc around <Subject 1> on a nearly pitch-black concert stage. A single overhead tungsten spotlight rims her dark hair, black velvet shoulders, and the curved glowing amber belly of the violin as her bow glides swiftly across fine silver strings with tiny puffs of rosin dust drifting through deep velvet shadows.

overall_soundscape:
Rich resonant solo violin legato echoing naturally in a dark wooden concert hall, subtle horsehair friction on taut strings.

non_diegetic_music:
N/A""",
    ),
    (
        "cyberpunk_rain_motorcycle",
        """subject_definitions:
<Subject 1>: A rider in a matte dark carbon helmet and wet black leather jacket leaning low on a sleek electric superbike slicing through a rain-drenched elevated highway at night.

summary:
High-speed kinetic tracking shot of a motorcycle weaving through neon-lit night traffic with crisp wet reflections and fast motion trails.

retention_analysis:
Rapid subject motion, dark wet leather speculars, and sharp glowing tail-light edges directly test fast-motion silhouette sharpness and zero micro-grid in dark zones.

detailed_description:
[Shot 1] Cinematography inspired by Greig Fraser on 35mm wide anamorphic lens, fluid 24fps low-slung car-mount tracking shot pacing <Subject 1> as the motorcycle accelerates hard across rain-slick dark asphalt. Crimson tail lights and cyan overhead gantry signs streak across the wet visor and black leather shoulders while fine rooster-tail mist sprays cleanly off the spinning rear tire.

overall_soundscape:
High-pitched whine of electric superbike motor surging, hiss of wet tires on rain-soaked asphalt, rushing wind turbulence.

non_diegetic_music:
Propulsive dark analog synth bassline and crisp electronic percussion.""",
    ),
    (
        "macro_eye_iris_reflection",
        """subject_definitions:
<Subject 1>: An extreme macro close-up of a young woman's hazel-green eye catching the sharp window reflection of a bright sunlit garden outside.

summary:
Extreme macro cinematography capturing microscopic iris fibers, individual curved eyelashes, wet corneal specular highlights, and fine skin pores.

retention_analysis:
Sub-pixel iris striations, individual eyelashes, and razor-sharp corneal reflections demand exact 1.00x 5B-VAE high-frequency fidelity with zero speckle halos.

detailed_description:
[Shot 1] Extreme 100mm macro cinema lens on 65mm digital sensor, fluid 24fps ultra-subtle push-in as <Subject 1> blinks once slowly and then focuses sharply toward the camera. Every radial amber and emerald fiber of the iris, fine tear-line moisture along the lower lid, individual dark eyelashes, and delicate sunlit skin pores around the eye remain tack-sharp against creamy shallow bokeh.

overall_soundscape:
Quiet intimate room tone, faint distant morning birdsong through an open window, soft gentle breath.

non_diegetic_music:
Delicate solo felt-piano notes with long airy sustain.""",
    ),
    (
        "studio_anime_mecha_hangar",
        """subject_definitions:
<Subject 1>: A massive angular white-and-gunmetal bipedal mecha standing tethered inside a cavernous dimly lit industrial maintenance hangar as welding sparks shower from catwalks above.

summary:
High-FPS theatrical anime sakuga crane shot rising past steel scaffolding toward a towering mecha bathed in cool fluorescent beams and orange sparks.

retention_analysis:
Clean ink linework, flat dark steel panels, volumetric light shafts, and tiny bright falling sparks test anime edge fidelity, dark panel uniformity, and zero fireflies.

detailed_description:
[Shot 1] High-FPS 24fps theatrical anime sakuga cinematography inspired by Studio MAPPA and ufotable with dramatic volumetric compositing, wide 24mm perspective sweeping steadily upward past wet steel catwalks toward the towering head and optical sensor of <Subject 1>. Sharp orange welding sparks cascade cleanly past matte slate armor plates and crisp mechanical warning stencils while pressurized steam vents hiss across cool blue floor lights.

overall_soundscape:
Metallic clank of overhead gantry chains, sharp crackle of arc welders, pressurized hydraulic steam release echoing through a vast hangar.

non_diegetic_music:
Tense orchestral brass swells layered with crisp modern cinematic percussion.""",
    ),
    (
        "golden_hour_wheat_field_run",
        """subject_definitions:
<Subject 1>: A young woman in a loose cream linen shirt running freely through a vast golden wheat field with her hand brushing the sunlit stalks at sunset.

summary:
Backlit golden-hour handheld tracking shot through thousands of swaying golden wheat stalks and flying pollen motes.

retention_analysis:
Dense overlapping thin stalks, backlit hair filaments, and warm high-dynamic-range sunset glare rigorously test fine high-frequency detail without aliasing or blurring.

detailed_description:
[Shot 1] Cinematography inspired by Emmanuel Lubezki on 35mm natural-light film, 35mm lens, fluid 24fps Steadicam glide moving alongside <Subject 1> as she runs through waist-high golden wheat. Low amber sunset light ignites every translucent wheat beard, strand of windswept hair, and drifting dust mote with crisp golden rim highlights while deep warm shadows ripple across the swaying field.

overall_soundscape:
Crisp dry rustle of hands brushing thousands of wheat stalks, soft footsteps on dry earth, warm summer evening breeze.

non_diegetic_music:
Warm soaring string ensemble with gentle acoustic guitar harmonics.""",
    ),
    (
        "underwater_coral_freediver",
        """subject_definitions:
<Subject 1>: A freediver in a matte black neoprene wetsuit and long carbon fins gliding effortlessly downward over a vibrant sunlit coral reef.

summary:
Graceful underwater wide tracking shot with shimmering turquoise sunbeams, smooth deep-blue ocean gradients, and drifting schools of tiny silver fish.

retention_analysis:
Large smooth cyan-to-navy water gradients and caustic light ribbons immediately reveal any 16px or 32px block banding or chroma drift.

detailed_description:
[Shot 1] Underwater 65mm IMAX cinema housing, 24mm rectilinear lens, fluid 24fps weightless tracking move gliding beside <Subject 1> descending smoothly above intricate staghorn coral formations. Crisp undulating sun caustics dance across the matte black wetsuit and reef textures while hundreds of tiny iridescent silver reef fish dart cleanly in unison against a silky deep-blue gradient ocean backdrop.

overall_soundscape:
Muffled deep underwater ambience, soft rhythmic rush of water over wetsuit, distant crackling snap of reef shrimp.

non_diegetic_music:
Ethereal ambient glass marimba and slow warm cello harmonics.""",
    ),
    (
        "black_panther_night_jungle",
        """subject_definitions:
<Subject 1>: A sleek melanistic black panther with glistening obsidian fur and piercing amber eyes stalking silently along a mossy fallen branch in a moonlit rainforest.

summary:
Low-light wildlife tele-cinema shot of a black panther emerging from dark misty foliage under cool silver moonlight.

retention_analysis:
Near-black fur texture moving through dark misty shadows is the ultimate torture test for eliminating dark-region 16px/32px grid artifacts.

detailed_description:
[Shot 1] Natural-history 65mm low-light cinematography, 135mm telephoto lens, fluid 24fps smooth pan tracking <Subject 1> stepping silently along wet mossy bark through silver night mist. Cool pale moonlight catches subtle muscular sheen across the jet-black coat, faint rosette patterns, delicate white whiskers, and glowing amber eyes while dark damp ferns sway softly in the foreground.

overall_soundscape:
Dense nocturnal rainforest chorus of tree frogs and cicadas, soft drip of dew from broad leaves, silent padded footsteps on wet moss.

non_diegetic_music:
Subtle low atmospheric drone with sparse wooden percussion.""",
    ),
    (
        "fine_print_newspaper_cafe",
        """subject_definitions:
<Subject 1>: A writer wearing tortoiseshell glasses seated at a marble Parisian cafe table turning the page of a crisp black-and-white broadsheet newspaper beside a steaming porcelain espresso cup.

summary:
Crisp daylight medium close-up featuring high-contrast fine typography, curling coffee steam, and glossy ceramic specular highlights.

retention_analysis:
Fine high-contrast newspaper text columns, eyeglass rim reflections, and delicate steam curls test razor-sharp high-frequency reconstruction without ringing.

detailed_description:
[Shot 1] Natural daylight 35mm cinema on 50mm prime lens, fluid 24fps subtle dolly-in across a sunlit marble bistro table toward <Subject 1>. Crisp overcast morning light illuminates dense columns of sharp black print on newsprint paper as his fingers crease and turn the page beside a gleaming white porcelain cup with delicate translucent espresso steam rising smoothly against dark mahogany cafe paneling.

overall_soundscape:
Crisp rustle and snap of turned newsprint paper, soft clink of porcelain saucer on marble, warm quiet morning cafe chatter in the distance.

non_diegetic_music:
Gentle jazz upright bass and soft brushed snare rhythm.""",
    ),
    (
        "ballet_dancer_spotlight_dust",
        """subject_definitions:
<Subject 1>: A ballet dancer in a flowing ivory silk rehearsal dress executing a fluid pirouette across a dark scuffed hardwood theatre stage.

summary:
High-contrast theatrical slow-track shot of flowing silk fabric, suspended rosin dust particles, and crisp overhead spotlight beam against pure black curtains.

retention_analysis:
Pure black velvet stage background paired with fine drifting dust motes and flowing translucent silk tests shadow cleanliness and fine motion detail simultaneously.

detailed_description:
[Shot 1] 65mm theatrical cinema, 50mm lens, fluid 24fps smooth dolly arc around <Subject 1> spinning gracefully inside a crisp conical beam of warm white light on an empty dark stage. Fine luminous rosin dust swirls cleanly through the air around her billowing ivory silk skirt while scuffed dark floorboards reflect soft warm highlights into deep clean shadow.

overall_soundscape:
Soft scrape and tap of satin pointe shoes across aged wooden stage boards, gentle whoosh of spinning silk fabric, resonant empty theatre air.

non_diegetic_music:
Expressive solo cello melody with delicate piano accompaniment.""",
    ),
    (
        "formula_pitstop_sparks",
        """subject_definitions:
<Subject 1>: A sleek carbon-fiber open-wheel race car slamming to a halt in a brightly lit night pit lane as four mechanics in fireproof suits swap slick tires in a blur of synchronized motion.

summary:
Ultra-kinetic motorsport tracking shot under stadium floodlights with metallic carbon weave, spinning wheel guns, and sharp sparks.

retention_analysis:
Rapid multi-subject choreography, dark carbon-fiber weave, bright overhead floodlights, and sharp metallic speculars stress both motion edges and dynamic range.

detailed_description:
[Shot 1] High-speed sports cinema inspired by Joseph Kosinski and Claudio Miranda, 28mm wide lens, fluid 24fps tight handheld push-in as <Subject 1> brakes hard onto fresh rubber marks under blazing stadium LEDs. Mechanics lunge forward cleanly with pneumatic impact guns spitting tiny bright sparks off titanium wheel nuts while heat shimmer ripples above the glowing rear exhaust and glossy painted livery.

overall_soundscape:
Searing shrill whine of pneumatic wheel guns, deep idling V6 hybrid turbo rumble, sharp squeal of hot racing slicks on painted pit concrete.

non_diegetic_music:
Tight pulsing electronic score with sharp industrial percussion hits.""",
    ),
    (
        "red_silk_opera_closeup",
        """subject_definitions:
<Subject 1>: A dramatic stage performer wearing an ornate crimson silk robe embroidered with intricate gold metallic thread standing beside a dark lacquered wooden pillar.

summary:
Richly saturated cinema close-up showcasing deep crimson textiles, fine metallic gold embroidery, and warm candlelit shadow gradients.

retention_analysis:
Highly saturated red fabrics and fine metallic gold stitching test chroma fidelity, sub-pixel texture sharpness, and clean shadow transitions without chroma bleed.

detailed_description:
[Shot 1] Cinematography inspired by Christopher Doyle on 35mm film, 65mm prime lens, fluid 24fps slow gliding close-up tracking <Subject 1> turning slowly as warm lantern light sweeps across the folds of her crimson silk sleeve. Every fine woven gold dragon stitch gleams crisply against lush saturated red silk while deep dark lacquer shadows frame the background cleanly.

overall_soundscape:
Soft crisp rustle of heavy embroidered silk fabric shifting, distant warm resonance of a single struck bronze gong, hushed hall ambience.

non_diegetic_music:
Lyrical erhu melody over gentle low orchestral strings.""",
    ),
    (
        "overcast_misty_fjord_boat",
        """subject_definitions:
<Subject 1>: A weathered dark-blue wooden fishing boat cutting steadily through glassy slate-grey fjord water beneath towering mist-shrouded granite cliffs.

summary:
Atmospheric Nordic wide shot balancing ultra-smooth cool fog gradients with razor-sharp geometric wake ripples across dark reflective water.

retention_analysis:
Expansive cool grey mist gradients next to crisp geometric water ripples simultaneously expose smooth-gradient block seams and micro-detail softness.

detailed_description:
[Shot 1] Nordic 65mm landscape cinematography inspired by Hoyte van Hoytema, 40mm lens, fluid 24fps smooth aerial-skimming tracking shot moving steadily ahead of <Subject 1>. Crisp V-shaped bow waves slice cleanly across mirror-like dark slate water, reflecting sheer wet granite cliffs and silky bands of drifting pale silver fjord mist beneath an overcast northern sky.

overall_soundscape:
Steady low chug of a marine diesel engine, crisp splash and lap of bow wake cutting cold water, distant echo of a single seabird crying across the fjord.

non_diegetic_music:
Minimalist Nordic ambient strings and soft resonant low brass.""",
    ),
]


def _load_pkg(name: str, pkg_dir: pathlib.Path):
    spec = importlib.util.spec_from_file_location(
        name, str(pkg_dir / "__init__.py"), submodule_search_locations=[str(pkg_dir)]
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _upload_gcs(bucket_name: str, gcs_prefix: str, local_path: pathlib.Path, rel_name: str | None = None) -> None:
    if not bucket_name:
        return
    try:
        from google.cloud import storage
        bname = bucket_name.replace("gs://", "").strip("/")
        blob_name = f"{gcs_prefix.strip('/')}/{rel_name or local_path.name}"
        storage.Client().bucket(bname).blob(blob_name).upload_from_filename(str(local_path))
        print(f"[GCS] Uploaded gs://{bname}/{blob_name}", flush=True)
    except Exception as exc:
        print(f"[GCS WARN] Failed to upload {local_path}: {exc}", flush=True)


def _download_gcs_cache(bucket_name: str, gcs_prefix: str, cache_dir: pathlib.Path) -> None:
    if not bucket_name:
        return
    try:
        from google.cloud import storage
        bname = bucket_name.replace("gs://", "").strip("/")
        prefix = f"{gcs_prefix.strip('/')}/cache/"
        blobs = list(storage.Client().bucket(bname).list_blobs(prefix=prefix))
        for b in blobs:
            fname = pathlib.Path(b.name).name
            if not fname.endswith(".pt"):
                continue
            dst = cache_dir / fname
            if not dst.exists():
                b.download_to_filename(str(dst))
                print(f"[GCS CACHE RESTORED] {fname}", flush=True)
    except Exception as exc:
        print(f"[GCS CACHE NOTE] {exc}", flush=True)


class TrainableDWDNormOut(nn.Module):
    """Out-of-place differentiable MiniMaxH3DWDNormOut (adapts cleanly to AnyFlow 2.0 or DWD hidden states)."""

    def __init__(self, hidden: int = 5376, t_dim: int = 8, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.linear = nn.Linear(t_dim, 2 * hidden)

    def forward(self, x: torch.Tensor, t_emb_row: torch.Tensor) -> torch.Tensor:
        scale, shift = self.linear(F.silu(t_emb_row)).to(x.dtype).chunk(2, dim=-1)
        normed = F.layer_norm(x, x.shape[-1:], eps=self.eps)
        return normed * (1.0 + scale) + shift


def sol_h3_forward_autograd(refiner, h_full: torch.Tensor, token_grid_size: tuple[int, int, int]) -> torch.Tensor:
    """Bit-exact out-of-place autograd forward for SolH3DWDHead across multi-block clips."""
    import comfy.ops
    from comfy.ldm.modules.attention import optimized_attention

    t, h, w = token_grid_size
    e_h, e_w = refiner.expansion
    T, H, W = t, h * e_h, w * e_w
    heads, dh, D, S, R = refiner.heads, refiner.dim_head, refiner.dim, refiner.num_global, refiner.ring
    dev = h_full.device

    geo = refiner._build_geometry(T, H, W)
    rows, slot_rows = geo["rows"], geo["slot_rows"]
    gslot = geo["gslot"].to(dev)
    shifts = [
        (
            sh["ids"].to(dev),
            [[(qi.to(dev), ki.to(dev)) for qi, ki in wins] for wins in sh["windows_at"]],
            sh["blocks_at"],
        )
        for sh in geo["shifts"]
    ]

    frames = h_full[0].view(t, h * w, -1)
    block_parts = []
    for b, (r0, r1) in enumerate(rows):
        f_blk = frames[b * refiner.block:(b + 1) * refiner.block]
        tok = refiner.feature_expand(f_blk).view(-1, h, w, e_h, e_w, D).permute(0, 1, 3, 2, 4, 5).reshape(-1, D)
        glob = torch.cat([comfy.ops.cast_to_input(refiner.register_tokens[0], tok), tok.new_zeros(1, D)], dim=0)
        block_parts.append(torch.cat([tok, glob], dim=0))
    x = torch.cat(block_parts, dim=0)

    for li, blk in enumerate(refiner.blocks):
        ids, windows_at, blocks_at = shifts[li % 2]

        def _sol_layer(x_in, _blk=blk, _ids=ids, _wat=windows_at, _bat=blocks_at):
            attn = _blk.attn
            q_ring = x_in.new_zeros((R * slot_rows, heads, dh))
            k_ring = x_in.new_zeros((R * slot_rows, heads, dh))
            v_ring = x_in.new_zeros((R * slot_rows, heads, dh))
            attn_ring = x_in.new_zeros((R * slot_rows, D))
            out_blocks: dict[int, torch.Tensor] = {}

            for b, (r0, r1) in enumerate(rows):
                s0 = (b % R) * slot_rows
                s1 = s0 + (r1 - r0)
                qkv = comfy.ops.linear_input_act(
                    attn.to_qkv, x_in[r0:r1], "rms_norm",
                    act_weight=_blk.norm1,
                )
                qq, kk, vv = qkv.view(1, r1 - r0, heads, 3 * dh).chunk(3, -1)
                qq, kk = attn.rms_rope(qq, kk, refiner.pos_embed(_ids[None, r0:r1].to(x_in.dtype)))
                qq, kk, vv = qq.to(x_in.dtype), kk.to(x_in.dtype), vv.to(x_in.dtype)
                slot_idx = torch.arange(s0, s1, device=dev)
                q_ring = q_ring.index_copy(0, slot_idx, qq[0])
                k_ring = k_ring.index_copy(0, slot_idx, kk[0])
                v_ring = v_ring.index_copy(0, slot_idx, vv[0])

                w_idx_list, w_val_list = [], []
                for qi, ki in _wat[b]:
                    w_out = attn.attention(*(tt.transpose(1, 2) for tt in (q_ring[qi], k_ring[ki], v_ring[ki])))
                    w_idx_list.append(qi.reshape(-1))
                    w_val_list.append(w_out.reshape(-1, D))
                gs = gslot[b]
                g_out = optimized_attention(
                    *(tt[None].transpose(1, 2) for tt in (q_ring[gs], k_ring[s0:s1], v_ring[s0:s1])),
                    heads, skip_reshape=True,
                )[0]
                w_idx_list.append(gs.reshape(-1))
                w_val_list.append(g_out.reshape(-1, D))
                attn_ring = attn_ring.index_copy(
                    0, torch.cat(w_idx_list, dim=0), torch.cat(w_val_list, dim=0).to(x_in.dtype)
                )

                for c in _bat[b]:
                    c0, c1 = rows[c]
                    cs = (c % R) * slot_rows
                    out_blocks[c] = _blk.post_attention(attn_ring[cs:cs + (c1 - c0)], x_in[c0:c1]).to(x_in.dtype)
            return torch.cat([out_blocks[c] for c in range(len(rows))], dim=0)

        if torch.is_grad_enabled() and x.requires_grad:
            x = checkpoint(_sol_layer, x, use_reentrant=False)
        else:
            x = _sol_layer(x)

    PATCH, PATCH_T, OUT_CH, FRAMES_TO_TRIM = 16, 4, 3, 3
    first_t = PATCH_T - FRAMES_TO_TRIM

    def _proj_pixels(x_in):
        pix_parts = []
        for r0, r1 in rows:
            n = (r1 - r0 - S) // (H * W)
            y = refiner.norm_out(x_in[r0:r1 - S]).view(n, H, W, D)
            pix_parts.append(
                refiner.first_frame_proj_out(y[:1]).view(H, W, OUT_CH, first_t, PATCH, PATCH)
                .permute(3, 2, 0, 4, 1, 5).reshape(first_t, OUT_CH, H * PATCH, W * PATCH)
            )
            if n > 1:
                pix_parts.append(
                    refiner.proj_out(y[1:]).view(n - 1, H, W, OUT_CH, PATCH_T, PATCH, PATCH)
                    .permute(0, 4, 3, 1, 5, 2, 6).reshape((n - 1) * PATCH_T, OUT_CH, H * PATCH, W * PATCH)
                )
        pixels = torch.cat(pix_parts, dim=0)
        mean = pixels.new_tensor((-0.03, -0.088, -0.188)).view(1, 3, 1, 1)
        std = pixels.new_tensor((0.458, 0.448, 0.45)).view(1, 3, 1, 1)
        return pixels * std + mean

    if torch.is_grad_enabled() and x.requires_grad:
        return checkpoint(_proj_pixels, x, use_reentrant=False)
    return _proj_pixels(x)


class UnnormalizedVGGPerceptual(nn.Module):
    def __init__(self, device):
        super().__init__()
        vgg = tv_models.vgg16(weights=tv_models.VGG16_Weights.IMAGENET1K_V1).features.eval().to(device)
        for p in vgg.parameters():
            p.requires_grad_(False)
        self.slices = nn.ModuleList([vgg[:4], vgg[4:9], vgg[9:16], vgg[16:23]])
        self.layer_weights = (0.6, 0.9, 1.1, 1.2)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1))

    def forward(self, pred_01: torch.Tensor, target_01: torch.Tensor) -> torch.Tensor:
        T, _, H, W = pred_01.shape
        idx = torch.linspace(0, T - 1, steps=min(T, 8), device=pred_01.device).long()
        x, y = pred_01[idx], target_01[idx]
        if H > 512 and W > 512:
            y0 = int(torch.randint(0, H - 512 + 1, (1,)).item())
            x0 = int(torch.randint(0, W - 512 + 1, (1,)).item())
            x = x[:, :, y0:y0 + 512, x0:x0 + 512]
            y = y[:, :, y0:y0 + 512, x0:x0 + 512]
        x = (x - self.mean) / self.std
        y = (y - self.mean) / self.std
        loss = pred_01.new_tensor(0.0)
        for w, sl in zip(self.layer_weights, self.slices):
            x, y = sl(x), sl(y)
            # Combine channel-normalized LPIPS-like cosine structure + amplitude L1 for crisp hands/pores/eyes
            xn = x / (x.pow(2).mean(dim=1, keepdim=True).sqrt() + 1e-6)
            yn = y / (y.pow(2).mean(dim=1, keepdim=True).sqrt() + 1e-6)
            loss = loss + w * (0.5 * F.l1_loss(x, y) + 0.5 * F.l1_loss(xn, yn))
        return loss / sum(self.layer_weights)


class PatchGANDiscriminator(nn.Module):
    """Lightweight spectral-norm 70x70 PatchGAN discriminator for crisp micro-detail & zero 16px grid."""

    def __init__(self, in_ch: int = 3, ndf: int = 48):
        super().__init__()
        sn = nn.utils.spectral_norm
        self.net = nn.Sequential(
            sn(nn.Conv2d(in_ch, ndf, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(ndf, ndf * 2, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(ndf * 2, ndf * 4, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(ndf * 4, ndf * 4, kernel_size=4, stride=1, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(ndf * 4, 1, kernel_size=4, stride=1, padding=1)),
        )

    def forward(self, x_m11: torch.Tensor) -> torch.Tensor:
        return self.net(x_m11)


def sample_gan_crops(pred_01: torch.Tensor, target_01: torch.Tensor, num_crops: int = 8, size: int = 256) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample aligned random spatial-temporal crops in [-1, 1] for PatchGAN training."""
    T, _, H, W = pred_01.shape
    f_idx = torch.randint(0, T, (num_crops,), device=pred_01.device)
    y0 = int(torch.randint(0, max(1, H - size + 1), (1,)).item())
    x0 = int(torch.randint(0, max(1, W - size + 1), (1,)).item())
    # Randomly align half of crops directly across 16px/32px seams
    p_crops = pred_01[f_idx, :, y0:y0 + size, x0:x0 + size] * 2.0 - 1.0
    t_crops = target_01[f_idx, :, y0:y0 + size, x0:x0 + size] * 2.0 - 1.0
    return p_crops, t_crops


def fft_highfreq_detail_loss(pred_01: torch.Tensor, target_01: torch.Tensor) -> torch.Tensor:
    """2D real-FFT high-frequency amplitude & log-spectrum matching (eliminates L1/MSE low-pass blur)."""
    T = pred_01.shape[0]
    idx = torch.linspace(0, T - 1, steps=min(T, 14), device=pred_01.device).long()
    lp = rgb_to_luma(pred_01[idx]).float()
    lt = rgb_to_luma(target_01[idx]).float()
    fp = torch.fft.rfft2(lp, norm="ortho")
    ft = torch.fft.rfft2(lt, norm="ortho")
    _, _, H, W2 = fp.shape
    fy = torch.fft.fftfreq(H, device=pred_01.device).view(1, 1, H, 1)
    fx = torch.fft.rfftfreq(pred_01.shape[-1], device=pred_01.device).view(1, 1, 1, W2)
    rad = torch.sqrt(fx * fx + fy * fy)
    # Emphasize mid-to-high spatial frequencies (r in [0.06, 0.5]) where hands/pores/eyes/grid live
    hf_w = (0.35 + 2.0 * (rad / 0.5).clamp(0.0, 1.0)).to(fp.real.dtype)
    mag_p = torch.sqrt(fp.real.square() + fp.imag.square() + 1e-8)
    mag_t = torch.sqrt(ft.real.square() + ft.imag.square() + 1e-8)
    l_log_mag = (hf_w * (torch.log1p(mag_p) - torch.log1p(mag_t)).abs()).mean()
    l_complex = (hf_w * (fp - ft).abs()).mean()
    return 0.65 * l_log_mag + 0.35 * l_complex


def rgb_to_luma(img_01: torch.Tensor) -> torch.Tensor:
    return 0.299 * img_01[:, 0:1] + 0.587 * img_01[:, 1:2] + 0.114 * img_01[:, 2:3]


def dc_luma_and_quantile_calibration_loss(pred_01: torch.Tensor, target_01: torch.Tensor) -> torch.Tensor:
    lp, lt = rgb_to_luma(pred_01), rgb_to_luma(target_01)
    l_dc = F.l1_loss(lp.mean(dim=(2, 3)), lt.mean(dim=(2, 3))) + F.l1_loss(pred_01.mean(dim=(2, 3)), target_01.mean(dim=(2, 3)))
    l_std = F.l1_loss(lp.std(dim=(2, 3)), lt.std(dim=(2, 3))) + F.l1_loss(pred_01.std(dim=(2, 3)), target_01.std(dim=(2, 3)))
    qs = torch.tensor([0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99], device=pred_01.device, dtype=pred_01.dtype)
    qp = torch.quantile(pred_01[:, :, ::2, ::2].flatten(2), qs, dim=-1)
    qt = torch.quantile(target_01[:, :, ::2, ::2].flatten(2), qs, dim=-1)
    return 2.0 * l_dc + 1.0 * l_std + 1.0 * F.l1_loss(qp, qt)


def laplacian_5b_vae_parity_loss(pred_01: torch.Tensor, target_01: torch.Tensor) -> tuple[torch.Tensor, float]:
    lp, lt = rgb_to_luma(pred_01), rgb_to_luma(target_01)
    lap_k = torch.tensor([[0.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 0.0]], device=pred_01.device, dtype=pred_01.dtype).view(1, 1, 3, 3)
    lap_p = F.conv2d(lp, lap_k)
    lap_t = F.conv2d(lt, lap_k)
    l_signed = F.l1_loss(lap_p, lap_t)
    std_p = torch.sqrt(lap_p.var(dim=(1, 2, 3)) + 1e-8)
    std_t = torch.sqrt(lap_t.var(dim=(1, 2, 3)) + 1e-8).detach()
    ratio = std_p / (std_t + 1e-6)
    l_ratio = (ratio - 1.0).abs().mean()
    sp, st = pred_01, target_01
    l_grad = pred_01.new_tensor(0.0)
    for w in (1.0, 0.75, 0.5):
        l_grad = l_grad + w * (
            F.l1_loss(sp[:, :, :, 1:] - sp[:, :, :, :-1], st[:, :, :, 1:] - st[:, :, :, :-1])
            + F.l1_loss(sp[:, :, 1:, :] - sp[:, :, :-1, :], st[:, :, 1:, :] - st[:, :, :-1, :])
        )
        sp, st = F.avg_pool2d(sp, 2), F.avg_pool2d(st, 2)
    return l_signed + 0.35 * l_ratio + 0.5 * (l_grad / 2.25), float(ratio.mean().detach())


def vae_margin_zero_speckle_loss(pred_01: torch.Tensor, target_01: torch.Tensor, margin: float = 0.025) -> tuple[torch.Tensor, float]:
    gp = rgb_to_luma(pred_01)
    gt = rgb_to_luma(target_01).detach()
    p_avg = (9.0 * F.avg_pool2d(F.pad(gp, (1, 1, 1, 1), mode="reflect"), 3, stride=1) - gp) / 8.0
    t_avg = (9.0 * F.avg_pool2d(F.pad(gt, (1, 1, 1, 1), mode="reflect"), 3, stride=1) - gt) / 8.0
    excess = F.relu((gp - p_avg).abs() - ((gt - t_avg).abs() + margin))
    ppm = float(((gp.detach() - p_avg.detach()) > 0.22).float().mean().item() * 1e6)
    return excess.mean() * 15.0, ppm


def hinged_16px_seam_loss(pred_01: torch.Tensor, floor: float = 1.00) -> tuple[torch.Tensor, float]:
    gx = (pred_01[:, :, :, 1:] - pred_01[:, :, :, :-1]).abs()
    gy = (pred_01[:, :, 1:, :] - pred_01[:, :, :-1, :]).abs()
    bx = gx[:, :, :, 15::16]
    mx = torch.ones(gx.shape[-1], dtype=torch.bool, device=pred_01.device)
    mx[15::16] = False
    ix = gx[:, :, :, mx]
    by = gy[:, :, 15::16, :]
    my = torch.ones(gy.shape[-2], dtype=torch.bool, device=pred_01.device)
    my[15::16] = False
    iy = gy[:, :, my, :]
    r16x = bx.mean() / (ix.mean().detach() + 1e-6)
    r16y = by.mean() / (iy.mean().detach() + 1e-6)
    return F.relu(r16x - floor) + F.relu(r16y - floor), float(0.5 * (r16x + r16y).detach())


def symmetric_boundary_curvature_loss(pred_01: torch.Tensor, target_01: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Symmetric 1st+2nd order seam matching at 16px (Sol patch) and 32px (H3 DiT token) boundaries,
    plus two-sided |r16 - 1.0| lock so seams neither jump (>1.0) nor pinch flat (<1.0, inverse grid).
    """
    gx_p = pred_01[:, :, :, 1:] - pred_01[:, :, :, :-1]
    gx_t = target_01[:, :, :, 1:] - target_01[:, :, :, :-1]
    gy_p = pred_01[:, :, 1:, :] - pred_01[:, :, :-1, :]
    gy_t = target_01[:, :, 1:, :] - target_01[:, :, :-1, :]

    # Two-sided r16 ratio lock around 1.00 (prevents BOTH step grid >1.0 and pinched inverse grid <1.0!)
    bx = gx_p[:, :, :, 15::16].abs()
    mx = torch.ones(gx_p.shape[-1], dtype=torch.bool, device=pred_01.device)
    mx[15::16] = False
    ix = gx_p[:, :, :, mx].abs()
    by = gy_p[:, :, 15::16, :].abs()
    my = torch.ones(gy_p.shape[-2], dtype=torch.bool, device=pred_01.device)
    my[15::16] = False
    iy = gy_p[:, :, my, :].abs()
    r16x = bx.mean() / (ix.mean().detach() + 1e-6)
    r16y = by.mean() / (iy.mean().detach() + 1e-6)
    l_r16 = (r16x - 1.0).abs() + (r16y - 1.0).abs()

    # Signed 1st-derivative & 2nd-derivative (curvature) L1 directly straddling 16px and 32px seams
    # A 1px bright/dark border line creates large 2nd-derivative spikes on BOTH sides (off-1..off+1);
    # matching signed 1st + 2nd derivatives to 5B-VAE GT eliminates seams with zero over-clamping!
    l_curv = pred_01.new_tensor(0.0)
    W = pred_01.shape[-1]
    H = pred_01.shape[-2]
    for stride, mult in ((16, 1.0), (32, 1.25)):
        off = stride - 1
        # Signed 1st derivative across seam (x=off -> off+1)
        l_d1 = F.l1_loss(gx_p[:, :, :, off::stride], gx_t[:, :, :, off::stride]) + F.l1_loss(
            gy_p[:, :, off::stride, :], gy_t[:, :, off::stride, :]
        )
        # Signed 2nd derivative (curvature) centered on left pixel (off) and right pixel (off+1)
        idx_x = torch.arange(off, W - 2, stride, device=pred_01.device)
        idx_y = torch.arange(off, H - 2, stride, device=pred_01.device)
        cx_l_p = pred_01[:, :, :, idx_x + 1] - 2.0 * pred_01[:, :, :, idx_x] + pred_01[:, :, :, idx_x - 1]
        cx_l_t = target_01[:, :, :, idx_x + 1] - 2.0 * target_01[:, :, :, idx_x] + target_01[:, :, :, idx_x - 1]
        cx_r_p = pred_01[:, :, :, idx_x + 2] - 2.0 * pred_01[:, :, :, idx_x + 1] + pred_01[:, :, :, idx_x]
        cx_r_t = target_01[:, :, :, idx_x + 2] - 2.0 * target_01[:, :, :, idx_x + 1] + target_01[:, :, :, idx_x]
        cy_l_p = pred_01[:, :, idx_y + 1, :] - 2.0 * pred_01[:, :, idx_y, :] + pred_01[:, :, idx_y - 1, :]
        cy_l_t = target_01[:, :, idx_y + 1, :] - 2.0 * target_01[:, :, idx_y, :] + target_01[:, :, idx_y - 1, :]
        cy_r_p = pred_01[:, :, idx_y + 2, :] - 2.0 * pred_01[:, :, idx_y + 1, :] + pred_01[:, :, idx_y, :]
        cy_r_t = target_01[:, :, idx_y + 2, :] - 2.0 * target_01[:, :, idx_y + 1, :] + target_01[:, :, idx_y, :]
        l_d2 = (
            F.l1_loss(cx_l_p, cx_l_t)
            + F.l1_loss(cx_r_p, cx_r_t)
            + F.l1_loss(cy_l_p, cy_l_t)
            + F.l1_loss(cy_r_p, cy_r_t)
        )
        l_curv = l_curv + mult * (l_d1 + 0.75 * l_d2)

    return 0.35 * l_r16 + 4.0 * l_curv, float(0.5 * (r16x + r16y).detach())


def extend_and_temporal_loss(
    pred_01: torch.Tensor,
    target_01: torch.Tensor,
    anchor_17f_01: torch.Tensor | None = None,
    overlap_frames: int = 17,
) -> torch.Tensor:
    T = pred_01.shape[0]
    dp = pred_01[1:] - pred_01[:-1]
    dt = target_01[1:] - target_01[:-1]
    loss = F.l1_loss(dp, dt)
    bnd = [t for t in range(T - 1) if (t % 17) in (0, 4, 8, 12, 16)]
    if bnd:
        bt = torch.tensor(bnd, device=pred_01.device, dtype=torch.long)
        loss = loss + 2.5 * F.l1_loss(dp[bt], dt[bt])
    if T >= 3:
        ddp = pred_01[2:] - 2.0 * pred_01[1:-1] + pred_01[:-2]
        ddt = target_01[2:] - 2.0 * target_01[1:-1] + target_01[:-2]
        loss = loss + 1.5 * F.l1_loss(ddp, ddt)
    if anchor_17f_01 is not None and T > overlap_frames:
        k = min(overlap_frames, anchor_17f_01.shape[0], T)
        loss = loss + 1.5 * F.l1_loss(pred_01[:k], anchor_17f_01[:k])
        loss = loss + 4.0 * F.l1_loss(dp[k - 1:k + 1], dt[k - 1:k + 1])
    return loss


@torch.no_grad()
def eval_fidelity_metrics(pred_01: torch.Tensor, target_01: torch.Tensor) -> dict:
    p255 = (pred_01.clamp(0.0, 1.0) * 255.0).round()
    t255 = (target_01.clamp(0.0, 1.0) * 255.0).round()
    lp = 0.299 * p255[:, 0] + 0.587 * p255[:, 1] + 0.114 * p255[:, 2]
    lt = 0.299 * t255[:, 0] + 0.587 * t255[:, 1] + 0.114 * t255[:, 2]
    mse = float(((lp - lt) ** 2).mean().item())
    psnr = 99.0 if mse == 0 else 10.0 * math.log10((255.0 ** 2) / mse)
    mae = float((lp - lt).abs().mean().item())
    luma_delta = float((lp.mean() - lt.mean()).item())
    lap_p = 4 * lp[:, 1:-1, 1:-1] - lp[:, :-2, 1:-1] - lp[:, 2:, 1:-1] - lp[:, 1:-1, :-2] - lp[:, 1:-1, 2:]
    lap_t = 4 * lt[:, 1:-1, 1:-1] - lt[:, :-2, 1:-1] - lt[:, 2:, 1:-1] - lt[:, 1:-1, :-2] - lt[:, 1:-1, 2:]
    sp = float(lap_p.var().item() ** 0.5)
    st = float(lap_t.var().item() ** 0.5)
    _, r16 = hinged_16px_seam_loss(pred_01.clamp(0.0, 1.0))
    _, ppm = vae_margin_zero_speckle_loss(pred_01.clamp(0.0, 1.0), target_01.clamp(0.0, 1.0))
    return {
        "psnr_db": round(psnr, 2),
        "mae": round(mae, 2),
        "sharp_ratio": round(sp / max(st, 1e-6), 3),
        "luma_delta": round(luma_delta, 2),
        "r16": round(r16, 3),
        "speckle_ppm": round(ppm, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfy-dir", type=pathlib.Path, required=True)
    ap.add_argument("--dwd-node-dir", type=pathlib.Path, required=True)
    ap.add_argument("--af2-node-dir", type=pathlib.Path, required=True)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--backbone", choices=["AnyFlow2_H3_Ref2VA_4step", "DWD_UltraFrame_v1.2"], default="AnyFlow2_H3_Ref2VA_4step")
    ap.add_argument("--stage-mode", choices=["TwoStage_3plus1", "SingleStage_4step"], default="SingleStage_4step")
    ap.add_argument("--num-clips", type=int, default=12)
    ap.add_argument("--extend-pairs", action="store_true", default=True)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=704)
    ap.add_argument("--low-width", type=int, default=640)
    ap.add_argument("--low-height", type=int, default=352)
    ap.add_argument("--frames", type=int, default=39)
    ap.add_argument("--steps", type=int, default=1800)
    ap.add_argument("--lr", type=float, default=2.0e-5)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--ema-decay", type=float, default=0.992)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--val-clips", type=int, default=4)
    ap.add_argument("--init-head-gcs", type=str, default="", help="Optional GCS blob path (gs://bucket/path.safetensors) to warm-resume head weights")
    ap.add_argument("--seed-cache-prefix", type=str, default="", help="Optional extra GCS prefix to seed already-cached .pt clips from (e.g. outputs/anyflow2_dwd_parity_clean_v6)")
    ap.add_argument("--gcs-bucket", type=str, default="")
    ap.add_argument("--gcs-prefix", type=str, default="outputs/anyflow2_dwd_parity_v7")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.out_dir / f"cache_{args.backbone.lower()}"
    cache_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(args.comfy_dir))
    import comfy.model_management as mm
    import comfy.ops
    import comfy.quant_ops
    import nodes as comfy_nodes
    from comfy_extras.nodes_custom_sampler import BasicGuider, KSamplerSelect, RandomNoise, SamplerCustomAdvanced
    from comfy_extras.nodes_hunyuan import LatentUpscaleModelLoader
    from comfy_extras.nodes_minimax_h3 import MiniMaxH3LatentUpscaleWithModel, MiniMaxH3ReferenceToVideo, MiniMaxH3SigmaShift

    # NEVER overwrite in-place `rms_rope_split_half_` with out-of-place eager_rope!
    # ComfyUI's MiniMaxH3 calls `rms_rope_split_half_(q, k, ...)` ignoring its return value.
    # Keep native CUDA RoPE intact during Phase 1; only hook out-of-place `rms_rope_split_half` in Phase 2 autograd.

    dwd_pkg = _load_pkg("dwd_ultraframe_pkg", args.dwd_node_dir)
    af2_pkg = _load_pkg("anyflow2_pkg", args.af2_node_dir)

    from anyflow2_pkg.anyflow2 import patch as af2_patch
    from anyflow2_pkg.anyflow2.basis import anyflow2_sigmas
    from anyflow2_pkg.anyflow2.nodes import AnyFlow2LoraLoader
    from dwd_ultraframe_pkg.dwd_runtime.pixel_post import PixelMicroRefiner3D
    from dwd_ultraframe_pkg.dwd_runtime.sol_h3 import SolH3DWDHead
    from dwd_ultraframe_pkg.extend_nodes import splice_stage1_continuation
    from dwd_ultraframe_pkg.nodes import DWDUltraFrameLoader, _compute_piflow_sigmas

    af2_patch.install()

    def _get_sigmas():
        if args.backbone == "AnyFlow2_H3_Ref2VA_4step":
            full = anyflow2_sigmas(steps=4, shift=12.0, final_step_size_scale=0.6)
            if args.stage_mode == "SingleStage_4step":
                return full, None
            return full[:4].clone(), full[3:].clone()
        full = _compute_piflow_sigmas(
            model=None, steps=4, min_raw_t=0.0, max_raw_t=1.0, final_step_size_scale=0.50, fallback_shift_video=12.0
        )
        if args.stage_mode == "SingleStage_4step":
            return full, None
        return full[:4].clone(), full[3:].clone()

    def _install_raw_hidden_capture(model, captured: dict):
        m = model.clone()
        orig_run = m.get_model_object("diffusion_model._run_blocks")

        def _hook(h, t_emb, mod_segments, layout, transformer_options):
            h = orig_run(h, t_emb, mod_segments, layout, transformer_options)
            sigmas = transformer_options.get("sigmas")
            sample_sigmas = transformer_options.get("sample_sigmas")
            if (
                sigmas is not None
                and sample_sigmas is not None
                and transformer_options.get("cond_or_uncond") == [0]
                and torch.isclose(sigmas.flatten()[0].float(), sample_sigmas[sample_sigmas > 0][-1].float().to(sigmas.device))
            ):
                _, latent_t, latent_h, latent_w, _ = layout.signature
                va, vb, _ = next(s for s in layout.segments if s[2] == "video")
                row = next(r for a, b, r in mod_segments if (a, b) == (va, vb)) // 3
                captured["h_raw"] = h[va:vb].detach().to(torch.bfloat16).cpu()
                assert torch.isfinite(captured["h_raw"]).all(), "Non-finite h_raw captured from DiT!"
                captured["t_emb_row"] = t_emb[row].detach().float().cpu()
                captured["grid"] = (int(latent_t), int(latent_h // 2), int(latent_w // 2))
            return h

        m.add_object_patch("diffusion_model._run_blocks", _hook)
        return m

    def _clone_latent_dict(lat_tmpl: dict) -> dict:
        out = dict(lat_tmpl)
        s = lat_tmpl["samples"]
        if getattr(s, "is_nested", False):
            from comfy.nested_tensor import NestedTensor
            out["samples"] = NestedTensor(tuple(t.clone() for t in s.unbind()))
        else:
            out["samples"] = s.clone()
        return out

    def _run_dit_only(model, upscaler, cond_lo, lat_lo_tmpl, cond_hi, seed, prev_stage1=None):
        sig1, sig2 = _get_sigmas()
        sampler = KSamplerSelect.execute("euler")[0]
        lat_lo = _clone_latent_dict(lat_lo_tmpl)
        with torch.inference_mode():
            if sig2 is None:
                if prev_stage1 is not None:
                    lat_lo, _, _ = splice_stage1_continuation(
                        target_latent=lat_lo, previous_stage1_latent=prev_stage1, overlap_frames=17
                    )
                captured = {}
                m_cap = _install_raw_hidden_capture(model, captured)
                out_lat, out_denoised = SamplerCustomAdvanced.execute(
                    RandomNoise.execute(seed)[0], BasicGuider.execute(m_cap, cond_lo)[0], sampler, sig1, lat_lo
                )
                stage1_for_extend = out_denoised
                final_samples = out_lat["samples"]
            else:
                if prev_stage1 is not None:
                    lat_lo, _, _ = splice_stage1_continuation(
                        target_latent=lat_lo, previous_stage1_latent=prev_stage1, overlap_frames=17
                    )
                _, s1_denoised = SamplerCustomAdvanced.execute(
                    RandomNoise.execute(seed)[0], BasicGuider.execute(model, cond_lo)[0], sampler, sig1, lat_lo
                )
                stage1_for_extend = s1_denoised
                lat_hi = MiniMaxH3LatentUpscaleWithModel.execute(
                    model=upscaler, samples=s1_denoised, width=args.width, height=args.height
                )[0]
                captured = {}
                m_cap = _install_raw_hidden_capture(model, captured)
                s2_out, _ = SamplerCustomAdvanced.execute(
                    RandomNoise.execute(seed + 1)[0], BasicGuider.execute(m_cap, cond_hi)[0], sampler, sig2, lat_hi
                )
                final_samples = s2_out["samples"]

        assert "h_raw" in captured, "Failed to capture final-step hidden states!"
        vid_lat = final_samples.unbind()[0] if getattr(final_samples, "is_nested", False) else final_samples
        return {
            "h_raw": captured["h_raw"],
            "t_emb_row": captured["t_emb_row"],
            "grid": captured["grid"],
            "vid_lat": vid_lat.detach().cpu(),
            "stage1_for_extend": stage1_for_extend,
        }

    # --- PHASE 1: 3-Pass Zero-Swap Caching (1A: Qwen3VL -> 1B: AnyFlow2 DiT + Upscaler -> 1C: 5B Video VAE) ---
    for spref in [p.strip() for p in args.seed_cache_prefix.split(",") if p.strip()]:
        _download_gcs_cache(args.gcs_bucket, spref, cache_dir)
    _download_gcs_cache(args.gcs_bucket, args.gcs_prefix, cache_dir)
    selected = TRAINING_PROMPTS[:args.num_clips]
    needed = []
    for idx, (slug, prompt_text) in enumerate(selected):
        base_path = cache_dir / f"{idx:02d}_{slug}_base.pt"
        ext_path = cache_dir / f"{idx:02d}_{slug}_extend17f.pt"
        if base_path.exists() and (not args.extend_pairs or ext_path.exists()):
            print(f"[CACHE SKIP] {slug}", flush=True)
        else:
            needed.append((idx, slug, prompt_text, base_path, ext_path))

    final_norm_eps = 1e-5
    if needed:
        print(
            f"=== PHASE 1A: Encoding {len(needed)} prompts with Qwen3VL (zero-swap pass) ===",
            flush=True,
        )
        clip = comfy_nodes.CLIPLoader().load_clip(
            "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "minimax", "default"
        )[0]
        encoded = {}
        with torch.inference_mode():
            for idx, slug, prompt_text, _, _ in needed:
                t0 = time.time()
                if args.stage_mode == "SingleStage_4step":
                    cond_lo, lat_lo = MiniMaxH3ReferenceToVideo.execute(
                        clip=clip, prompt=prompt_text, width=args.width, height=args.height,
                        length=args.frames, ref_image_size="match"
                    )
                    cond_hi = cond_lo
                else:
                    cond_lo, lat_lo = MiniMaxH3ReferenceToVideo.execute(
                        clip=clip, prompt=prompt_text, width=args.low_width, height=args.low_height,
                        length=args.frames, ref_image_size="match"
                    )
                    cond_hi, _ = MiniMaxH3ReferenceToVideo.execute(
                        clip=clip, prompt=prompt_text, width=args.width, height=args.height,
                        length=args.frames, ref_image_size="match"
                    )
                encoded[idx] = (cond_lo, lat_lo, cond_hi)
                print(f"[ENCODE {idx+1}/{len(selected)}] {slug} ({time.time()-t0:.1f}s)", flush=True)
        del clip
        mm.unload_all_models()
        gc.collect()
        torch.cuda.empty_cache()

        print(
            f"=== PHASE 1B: Sampling {len(needed)} scenes (extend_pairs={args.extend_pairs}) on {args.backbone} ({args.stage_mode}) ===",
            flush=True,
        )
        base_model = comfy_nodes.UNETLoader().load_unet(
            "minimax_h3_ref2va_pruned_int8_convrot.safetensors", "default"
        )[0]
        if args.backbone == "AnyFlow2_H3_Ref2VA_4step":
            model = AnyFlow2LoraLoader().load(base_model, "AnyFlow2-H3-Ref2VA-33B-4step.pt", 1.0)[0]
            model = MiniMaxH3SigmaShift.execute(model=model, shift_video=12.0, shift_audio=3.0)[0]
        else:
            model = DWDUltraFrameLoader().load_ultraframe(
                model=base_model,
                adapter_name="DWD_Ultraframe.safetensors",
                adapter_strength=1.0,
                shift_video=12.0,
                shift_audio=6.0,
                enable_sparse_attention=True,
                dense_blocks="0, 1",
                sparse_tau=1.0,
                sparse_start_percent=0.0,
                auto_download_if_missing=True,
                attention_preset="Fast Sparse (dense 0,1 | tau 1.0 — Fastest)",
            )[0]
        final_norm_eps = float(getattr(model.model.diffusion_model.final_layer.norm, "eps", 1e-5))
        upscaler = (
            LatentUpscaleModelLoader.execute("h3_upscaler_lms_v0.1.safetensors")[0]
            if args.stage_mode == "TwoStage_3plus1"
            else None
        )

        raw_records = []
        for idx, slug, _, base_path, ext_path in needed:
            cond_lo, lat_lo, cond_hi = encoded[idx]
            t0 = time.time()
            seg1 = _run_dit_only(model, upscaler, cond_lo, lat_lo, cond_hi, seed=2000 + idx * 10)
            raw_base = cache_dir / f".raw_{base_path.name}"
            torch.save(
                {
                    "h_raw": seg1["h_raw"],
                    "t_emb_row": seg1["t_emb_row"],
                    "grid": seg1["grid"],
                    "vid_lat": seg1["vid_lat"],
                    "is_extend": False,
                    "slug": slug,
                },
                raw_base,
            )
            print(f"[SAMPLE {idx+1}/{len(selected)}] {base_path.name} ({time.time()-t0:.1f}s)", flush=True)

            raw_ext = None
            if args.extend_pairs:
                t1 = time.time()
                seg2 = _run_dit_only(
                    model, upscaler, cond_lo, lat_lo, cond_hi,
                    seed=5000 + idx * 10, prev_stage1=seg1["stage1_for_extend"]
                )
                raw_ext = cache_dir / f".raw_{ext_path.name}"
                torch.save(
                    {
                        "h_raw": seg2["h_raw"],
                        "t_emb_row": seg2["t_emb_row"],
                        "grid": seg2["grid"],
                        "vid_lat": seg2["vid_lat"],
                        "is_extend": True,
                        "overlap_frames": 17,
                        "slug": f"{slug}_extend17f",
                    },
                    raw_ext,
                )
                print(f"[SAMPLE {idx+1}/{len(selected)}] {ext_path.name} (17f extend, {time.time()-t1:.1f}s)", flush=True)
            raw_records.append((idx, slug, base_path, ext_path, raw_base, raw_ext))
            del seg1
            if args.extend_pairs:
                del seg2
            torch.cuda.empty_cache()

        del encoded, base_model, model, upscaler
        mm.unload_all_models()
        gc.collect()
        torch.cuda.empty_cache()

        print(f"=== PHASE 1C: Decoding {len(raw_records)} scenes with 5B Video VAE (zero-swap pass) ===", flush=True)
        vae_vid = comfy_nodes.VAELoader().load_vae("minimax_h3_video_vae_fp16.safetensors")[0]
        with torch.inference_mode():
            for idx, slug, base_path, ext_path, raw_base, raw_ext in raw_records:
                t0 = time.time()
                rb = torch.load(raw_base, map_location="cpu", weights_only=True)
                y_5b = vae_vid.decode(rb["vid_lat"])
                if y_5b.ndim == 5:
                    y_5b = y_5b.reshape(-1, y_5b.shape[-3], y_5b.shape[-2], y_5b.shape[-1])
                y_5b_u8 = y_5b.detach().float().clamp(0.0, 1.0).permute(0, 3, 1, 2).mul(255.0).round().to(torch.uint8).cpu()
                torch.save(
                    {
                        "h_raw": rb["h_raw"],
                        "t_emb_row": rb["t_emb_row"],
                        "grid": rb["grid"],
                        "y_5b_u8": y_5b_u8,
                        "is_extend": False,
                        "slug": slug,
                    },
                    base_path,
                )
                raw_base.unlink(missing_ok=True)
                _upload_gcs(args.gcs_bucket, args.gcs_prefix, base_path, rel_name=f"cache/{base_path.name}")
                print(
                    f"[CACHE {idx+1}/{len(selected)}] {base_path.name} ({time.time()-t0:.1f}s | "
                    f"u8 min={int(y_5b_u8.min())} max={int(y_5b_u8.max())} std={float(y_5b_u8.float().std()):.1f})",
                    flush=True,
                )
                if idx in (0, 1, 12, 14, 18, len(selected) - 1):
                    mid_f = y_5b_u8[y_5b_u8.shape[0] // 2].permute(1, 2, 0).numpy()
                    s_png = args.out_dir / f"sanity_clip{idx:02d}_{slug}_5bvae_gt.png"
                    Image.fromarray(mid_f).save(s_png)
                    _upload_gcs(args.gcs_bucket, args.gcs_prefix, s_png)

                if raw_ext is not None:
                    t1 = time.time()
                    trim_prev = 5 if (y_5b_u8.shape[0] % 17 == 5) else 0
                    end_idx = y_5b_u8.shape[0] - trim_prev
                    anchor_17f_u8 = y_5b_u8[end_idx - 17:end_idx].clone()
                    rext = torch.load(raw_ext, map_location="cpu", weights_only=True)
                    y_ext = vae_vid.decode(rext["vid_lat"])
                    if y_ext.ndim == 5:
                        y_ext = y_ext.reshape(-1, y_ext.shape[-3], y_ext.shape[-2], y_ext.shape[-1])
                    y_ext_u8 = y_ext.detach().float().clamp(0.0, 1.0).permute(0, 3, 1, 2).mul(255.0).round().to(torch.uint8).cpu()
                    torch.save(
                        {
                            "h_raw": rext["h_raw"],
                            "t_emb_row": rext["t_emb_row"],
                            "grid": rext["grid"],
                            "y_5b_u8": y_ext_u8,
                            "anchor_17f_u8": anchor_17f_u8,
                            "is_extend": True,
                            "overlap_frames": 17,
                            "slug": f"{slug}_extend17f",
                        },
                        ext_path,
                    )
                    raw_ext.unlink(missing_ok=True)
                    _upload_gcs(args.gcs_bucket, args.gcs_prefix, ext_path, rel_name=f"cache/{ext_path.name}")
                    print(f"[CACHE {idx+1}/{len(selected)}] {ext_path.name} (17f extend, {time.time()-t1:.1f}s)", flush=True)

        del vae_vid
        mm.unload_all_models()
        gc.collect()
        torch.cuda.empty_cache()

    # --- PHASE 2: Train Joint dwd_norm_out + SolH3DWDHead in FP32 ---
    # Safe to enable eager differentiable out-of-place rms_rope_split_half ONLY now (Phase 1 DiT is unloaded).
    try:
        import comfy_kitchen.backends.eager.rope as eager_rope
        comfy.quant_ops.ck.rms_rope_split_half = eager_rope.rms_rope_split_half
    except Exception as exc:
        print("Note: eager rope hook skipped:", exc, flush=True)

    device = torch.device("cuda")
    all_files = sorted(cache_dir.glob("*.pt"))
    # Balanced held-out val split spanning dark neon, storm 17f extend, dark velvet shadow, and macro 17f extend
    target_val_names = {
        "03_tokyo_neon_crosswalk_base.pt",
        "08_coastal_lighthouse_storm_extend17f.pt",
        "12_dark_velvet_stage_violin_base.pt",
        "14_macro_eye_iris_reflection_extend17f.pt",
    }
    val_files = [f for f in all_files if f.name in target_val_names]
    if not val_files:
        val_files = all_files[-args.val_clips:]
    val_set = {f.name for f in val_files}
    train_files = [f for f in all_files if f.name not in val_set]
    print(f"=== PHASE 2: Training {args.steps} steps (grad_accum={args.grad_accum}, ema={args.ema_decay}) on {len(train_files)} train / {len(val_files)} val clips: {[f.name for f in val_files]} ===", flush=True)

    # Load head weights (optional warm-resume from previous GCS checkpoint, else stock DWD_Ultraframe.safetensors)
    init_path = args.comfy_dir / "models" / "loras" / "DWD_Ultraframe.safetensors"
    if args.init_head_gcs:
        try:
            from google.cloud import storage
            uri = args.init_head_gcs.replace("gs://", "")
            bname, blob_path = uri.split("/", 1)
            dl_init = args.out_dir / "init_head_resume.safetensors"
            storage.Client().bucket(bname).blob(blob_path).download_to_filename(str(dl_init))
            init_path = dl_init
            print(f"[WARM RESUME] Loaded init head from {args.init_head_gcs}", flush=True)
        except Exception as exc:
            print(f"[WARM RESUME WARN] Could not load {args.init_head_gcs} ({exc}); falling back to DWD_Ultraframe.safetensors", flush=True)

    raw_dwd = load_file(str(init_path))
    norm_sd = {k[len("dwd_norm_out."):]: v.float() for k, v in raw_dwd.items() if k.startswith("dwd_norm_out.")}
    head_sd = {k[len("dwd_pixel_refiner."):]: v.float() for k, v in raw_dwd.items() if k.startswith("dwd_pixel_refiner.")}
    post_sd_init = {k[len("dwd_pixel_post."):]: v.float() for k, v in raw_dwd.items() if k.startswith("dwd_pixel_post.")}
    hidden_dim = int(norm_sd["linear.weight"].shape[0]) // 2
    t_dim = int(norm_sd["linear.weight"].shape[1])
    print(f"[HEAD INIT] hidden={hidden_dim}, t_dim={t_dim}, eps={final_norm_eps}, has_pixel_post={bool(post_sd_init)}", flush=True)

    mm.in_training = True
    norm_out = TrainableDWDNormOut(hidden=hidden_dim, t_dim=t_dim, eps=final_norm_eps).to(device=device, dtype=torch.float32)
    norm_out.load_state_dict(norm_sd, strict=True)
    head = SolH3DWDHead.from_state_dict(
        head_sd,
        in_channels=hidden_dim,
        pixel_patch_size=(32, 32),
        dtype=torch.float32,
        device=device,
        operations=comfy.ops.disable_weight_init,
    )
    head.load_state_dict(head_sd, strict=True)
    head = head.to(device=device, dtype=torch.float32)

    pixel_post = PixelMicroRefiner3D(base_ch=32, mid_ch=48).to(device=device, dtype=torch.float32)
    if post_sd_init:
        pixel_post.load_state_dict(post_sd_init, strict=True)
    post_sd = {k: v.detach().cpu().float().clone() for k, v in pixel_post.state_dict().items()}
    post_params = sum(p.numel() for p in pixel_post.parameters())
    print(f"[PIXEL POST] PixelMicroRefiner3D initialized ({post_params/1e6:.2f}M params, ~{post_params*2/1024**2:.2f} MiB FP16)", flush=True)

    # EMA shadow copies on CPU (zero extra GPU VRAM!)
    ema_norm_sd = {k: v.detach().cpu().float().clone() for k, v in norm_out.state_dict().items()}
    ema_head_sd = {k: v.detach().cpu().float().clone() for k, v in head.state_dict().items()}
    ema_post_sd = {k: v.detach().cpu().float().clone() for k, v in pixel_post.state_dict().items()}
    ema_updates = 0

    def _update_ema():
        nonlocal ema_updates
        ema_updates += 1
        d = min(args.ema_decay, (1.0 + ema_updates) / (10.0 + ema_updates))
        with torch.no_grad():
            for k, v in norm_out.state_dict().items():
                ema_norm_sd[k].mul_(d).add_(v.detach().cpu().float(), alpha=1.0 - d)
            for k, v in head.state_dict().items():
                ema_head_sd[k].mul_(d).add_(v.detach().cpu().float(), alpha=1.0 - d)
            for k, v in pixel_post.state_dict().items():
                ema_post_sd[k].mul_(d).add_(v.detach().cpu().float(), alpha=1.0 - d)

    vgg = UnnormalizedVGGPerceptual(device)
    disc = PatchGANDiscriminator(in_ch=3, ndf=48).to(device=device, dtype=torch.float32)
    opt_d = torch.optim.Adam(disc.parameters(), lr=1.5e-4, betas=(0.0, 0.9))

    opt = torch.optim.AdamW(
        [
            {"params": norm_out.parameters(), "lr": args.lr * 2.0},
            {"params": head.parameters(), "lr": args.lr},
            {"params": pixel_post.parameters(), "lr": args.lr * 8.0},
        ],
        weight_decay=1e-3,
        betas=(0.9, 0.99),
    )
    grad_accum = max(1, int(args.grad_accum))
    total_opt_steps = max(1, math.ceil(args.steps / grad_accum))
    warmup_opt_steps = min(25, max(5, total_opt_steps // 15))

    def _lr_lambda(opt_step: int) -> float:
        if opt_step < warmup_opt_steps:
            return 0.2 + 0.8 * (opt_step / float(max(1, warmup_opt_steps)))
        prog = (opt_step - warmup_opt_steps) / float(max(1, total_opt_steps - warmup_opt_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

    def _fwd(hr, te, grid):
        assert torch.isfinite(hr).all(), "Non-finite h_raw in training cache!"
        with torch.amp.autocast("cuda", enabled=False):
            h_norm = norm_out(hr.float(), te.float())[None]
        raw_m11 = sol_h3_forward_autograd(head, h_norm.to(torch.bfloat16), grid)
        return pixel_post(raw_m11)

    @torch.no_grad()
    def _eval_current(tag: str, step_label: int) -> dict:
        norm_out.eval()
        head.eval()
        pixel_post.eval()
        agg = {"psnr_db": [], "mae": [], "sharp_ratio": [], "luma_delta": [], "r16": [], "speckle_ppm": []}
        for vf in val_files:
            it = torch.load(vf, map_location="cpu", weights_only=True)
            hr = it["h_raw"].to(device=device, dtype=torch.float32)
            te = it["t_emb_row"].to(device=device, dtype=torch.float32)
            gt = it["y_5b_u8"].to(device=device, dtype=torch.float32) / 255.0
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred_m11 = _fwd(hr, te, tuple(int(x) for x in it["grid"]))
            m = eval_fidelity_metrics((pred_m11.float() + 1.0) * 0.5, gt)
            for k in agg:
                agg[k].append(m[k])
        summary = {k: round(sum(v) / len(v), 3) for k, v in agg.items()}
        print(
            f"[VAL {tag:3s} step={step_label:4d}] PSNR={summary['psnr_db']:.2f} dB | MAE={summary['mae']:.2f} | "
            f"Sharp={summary['sharp_ratio']:.3f}x | Luma={summary['luma_delta']:+.2f} | "
            f"r16={summary['r16']:.3f} | Speckle={summary['speckle_ppm']:.2f} ppm",
            flush=True,
        )
        norm_out.train()
        head.train()
        pixel_post.train()
        return summary

    def _score_val(v: dict) -> float:
        return (
            v["psnr_db"]
            - 2.0 * abs(1.0 - min(v["sharp_ratio"], 1.05))
            - 0.15 * abs(v["luma_delta"])
            - 2.5 * abs(v["r16"] - 1.0)
            - 0.03 * max(0.0, v["speckle_ppm"] - 5.0)
        )

    history = []
    v0 = _eval_current("RAW", 0)
    history.append({"step": 0, "source": "RAW", **v0})
    best_score = _score_val(v0) - 0.5
    best_norm_sd = {k: v.detach().cpu().clone() for k, v in norm_out.state_dict().items()}
    best_head_sd = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
    best_post_sd = {k: v.detach().cpu().clone() for k, v in pixel_post.state_dict().items()}

    t_train = time.time()
    opt.zero_grad(set_to_none=True)
    # Use a coprime stride so every step cycles cleanly across all contrasting scenes
    stride_coprime = next(s for s in (13, 11, 7, 5, 3, 1) if math.gcd(s, max(1, len(train_files))) == 1)
    gan_start_step = 120
    last_d_loss = 0.0
    for step in range(1, args.steps + 1):
        order_idx = ((step - 1) * stride_coprime) % len(train_files)
        fpath = train_files[order_idx]
        it = torch.load(fpath, map_location="cpu", weights_only=True)
        hr = it["h_raw"].to(device=device, dtype=torch.float32)
        te = it["t_emb_row"].to(device=device, dtype=torch.float32)
        gt = it["y_5b_u8"].to(device=device, dtype=torch.float32) / 255.0
        anchor = it["anchor_17f_u8"].to(device=device, dtype=torch.float32) / 255.0 if "anchor_17f_u8" in it else None
        grid = tuple(int(x) for x in it["grid"])

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pred_m11 = _fwd(hr, te, grid)
        pred_01 = (pred_m11.float() + 1.0) * 0.5

        # Update PatchGAN Discriminator on detached fake vs real 5B-VAE crops (warm up D starting at step 60)
        if step >= 60:
            p_cr, t_cr = sample_gan_crops(pred_01.detach().clamp(0.0, 1.0), gt, num_crops=8, size=256)
            opt_d.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                d_real = disc(t_cr)
                d_fake = disc(p_cr)
                loss_d = 0.5 * (F.relu(1.0 - d_real.float()).mean() + F.relu(1.0 + d_fake.float()).mean())
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
            opt_d.step()
            last_d_loss = float(loss_d.item())

        # Charbonnier L1 (NO blurry MSE!) + High-Freq FFT + Multi-Layer Normalized VGG + Symmetric Seam + PatchGAN
        l_rgb = torch.sqrt((pred_01 - gt).square() + 1e-6).mean()
        l_dc = dc_luma_and_quantile_calibration_loss(pred_01, gt)
        l_lap, sharp_r = laplacian_5b_vae_parity_loss(pred_01, gt)
        l_fft = fft_highfreq_detail_loss(pred_01, gt)
        l_spk, ppm = vae_margin_zero_speckle_loss(pred_01, gt, margin=0.025)
        l_sym_seam, r16 = symmetric_boundary_curvature_loss(pred_01, gt)
        l_temp = extend_and_temporal_loss(pred_01, gt, anchor_17f_01=anchor, overlap_frames=int(it.get("overlap_frames", 17)))
        l_vgg = vgg(pred_01.clamp(0.0, 1.0), gt)

        l_gan = pred_01.new_tensor(0.0)
        adv_w = 0.0
        if step >= gan_start_step:
            adv_w = 0.025 * min(1.0, (step - gan_start_step) / 160.0)
            p_cr_g, _ = sample_gan_crops(pred_01.clamp(0.0, 1.0), gt, num_crops=8, size=256)
            for p in disc.parameters():
                p.requires_grad_(False)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                l_gan = -disc(p_cr_g).float().mean()
            for p in disc.parameters():
                p.requires_grad_(True)

        loss = (
            0.90 * l_rgb
            + 0.55 * l_dc
            + 0.50 * l_lap
            + 0.45 * l_fft
            + 0.35 * l_spk
            + 0.65 * l_sym_seam
            + 0.45 * l_temp
            + 0.55 * l_vgg
            + adv_w * l_gan
        )
        (loss / grad_accum).backward()
        if step % grad_accum == 0 or step == args.steps:
            all_params = list(norm_out.parameters()) + list(head.parameters()) + list(pixel_post.parameters())
            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            sched.step()
            _update_ema()

        if step % 40 == 0 or step == 1:
            cur_lr = opt.param_groups[1]["lr"]
            print(
                f"step {step:4d}/{args.steps} | lr={cur_lr:.2e} | loss={loss.item():.4f} "
                f"(rgb={l_rgb.item():.4f}, fft={l_fft.item():.4f}, vgg={l_vgg.item():.4f}, sseam={l_sym_seam.item():.4f}, "
                f"d={last_d_loss:.3f} adv_w={adv_w:.3f}) | sharp={sharp_r:.2f}x r16={r16:.3f} ppm={ppm:.1f} | {time.time()-t_train:.0f}s",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            val_raw = _eval_current("RAW", step)
            # Also evaluate EMA weights cleanly by swapping CPU backup
            saved_raw_norm = {k: v.detach().cpu().clone() for k, v in norm_out.state_dict().items()}
            saved_raw_head = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            saved_raw_post = {k: v.detach().cpu().clone() for k, v in pixel_post.state_dict().items()}
            norm_out.load_state_dict({k: v.to(device=device, dtype=torch.float32) for k, v in ema_norm_sd.items()}, strict=True)
            head.load_state_dict({k: v.to(device=device, dtype=torch.float32) for k, v in ema_head_sd.items()}, strict=True)
            pixel_post.load_state_dict({k: v.to(device=device, dtype=torch.float32) for k, v in ema_post_sd.items()}, strict=True)
            val_ema = _eval_current("EMA", step)
            norm_out.load_state_dict({k: v.to(device=device, dtype=torch.float32) for k, v in saved_raw_norm.items()}, strict=True)
            head.load_state_dict({k: v.to(device=device, dtype=torch.float32) for k, v in saved_raw_head.items()}, strict=True)
            pixel_post.load_state_dict({k: v.to(device=device, dtype=torch.float32) for k, v in saved_raw_post.items()}, strict=True)

            pick_ema = _score_val(val_ema) >= _score_val(val_raw)
            val = val_ema if pick_ema else val_raw
            src_tag = "EMA" if pick_ema else "RAW"
            history.append({"step": step, "source": src_tag, **val})
            composite = _score_val(val)
            if composite > best_score and 0.90 <= val["r16"] <= 1.08:
                best_score = composite
                best_norm_sd = {k: v.clone() for k, v in (ema_norm_sd if pick_ema else saved_raw_norm).items()}
                best_head_sd = {k: v.clone() for k, v in (ema_head_sd if pick_ema else saved_raw_head).items()}
                best_post_sd = {k: v.clone() for k, v in (ema_post_sd if pick_ema else saved_raw_post).items()}
                ckpt = {f"dwd_norm_out.{k}": v.to(torch.float16).contiguous() for k, v in best_norm_sd.items()}
                ckpt.update({f"dwd_pixel_refiner.{k}": v.to(torch.float16).contiguous() for k, v in best_head_sd.items()})
                ckpt.update({f"dwd_pixel_post.{k}": v.to(torch.float16).contiguous() for k, v in best_post_sd.items()})
                out_ckpt = args.out_dir / f"{args.backbone}_SolH3DWDHead_FP16.safetensors"
                save_file(ckpt, str(out_ckpt))
                _upload_gcs(args.gcs_bucket, args.gcs_prefix, out_ckpt)
                print(f"[NEW BEST {src_tag} @ step {step}] PSNR={val['psnr_db']:.2f} dB r16={val['r16']:.3f} (score={composite:.2f})", flush=True)

    # Always also save final EMA checkpoint so perceptual/GAN sharp model is preserved even if PSNR trades 0.1dB for sharpness
    final_ema_ckpt = {f"dwd_norm_out.{k}": v.to(torch.float16).contiguous() for k, v in ema_norm_sd.items()}
    final_ema_ckpt.update({f"dwd_pixel_refiner.{k}": v.to(torch.float16).contiguous() for k, v in ema_head_sd.items()})
    final_ema_ckpt.update({f"dwd_pixel_post.{k}": v.to(torch.float16).contiguous() for k, v in ema_post_sd.items()})
    final_ema_path = args.out_dir / f"{args.backbone}_SolH3DWDHead_FINAL_EMA_FP16.safetensors"
    save_file(final_ema_ckpt, str(final_ema_path))
    _upload_gcs(args.gcs_bucket, args.gcs_prefix, final_ema_path)

    # --- PHASE 3: Save curves, metrics JSON, and 1:1 crop visual comparisons ---
    hist_path = args.out_dir / "metrics_history.json"
    hist_path.write_text(json.dumps({"backbone": args.backbone, "stage_mode": args.stage_mode, "history": history}, indent=2), encoding="utf-8")
    _upload_gcs(args.gcs_bucket, args.gcs_prefix, hist_path)

    xs = [h["step"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(xs, [h["psnr_db"] for h in history], marker="o")
    axes[0].set_title(f"{args.backbone} Val PSNR (dB)")
    axes[1].plot(xs, [h["sharp_ratio"] for h in history], marker="o", color="tab:orange")
    axes[1].axhline(1.0, ls="--", color="gray")
    axes[1].set_title("Sharpness Ratio (DWD / 5B)")
    axes[2].plot(xs, [h["luma_delta"] for h in history], marker="o", color="tab:green")
    axes[2].axhline(0.0, ls="--", color="gray")
    axes[2].set_title("Mean Luma Delta (0.0 = exact)")
    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.set_xlabel("Step")
    plt.tight_layout()
    curve_path = args.out_dir / "parity_training_curves.png"
    plt.savefig(str(curve_path), dpi=140)
    _upload_gcs(args.gcs_bucket, args.gcs_prefix, curve_path)

    def _save_crop_board(vf: pathlib.Path, out_name: str, boost_shadows: bool = False):
        it = torch.load(vf, map_location="cpu", weights_only=True)
        hr = it["h_raw"].to(device=device, dtype=torch.float32)
        te = it["t_emb_row"].to(device=device, dtype=torch.float32)
        gt = it["y_5b_u8"].to(device=device, dtype=torch.float32) / 255.0
        grid = tuple(int(x) for x in it["grid"])

        norm_out.load_state_dict(norm_sd, strict=True)
        head.load_state_dict(head_sd, strict=True)
        pixel_post.load_state_dict({k: v.to(device=device, dtype=torch.float32) for k, v in post_sd.items()}, strict=True)
        norm_out.eval(); head.eval(); pixel_post.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            b01 = (_fwd(hr, te, grid).float() + 1.0) * 0.5
        # Render final EMA weights (sharper post-GAN micro-detail + zero grid!)
        norm_out.load_state_dict({k: v.to(device=device, dtype=torch.float32) for k, v in ema_norm_sd.items()}, strict=True)
        head.load_state_dict({k: v.to(device=device, dtype=torch.float32) for k, v in ema_head_sd.items()}, strict=True)
        pixel_post.load_state_dict({k: v.to(device=device, dtype=torch.float32) for k, v in ema_post_sd.items()}, strict=True)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            a01 = (_fwd(hr, te, grid).float() + 1.0) * 0.5

        mb, ma = eval_fidelity_metrics(b01, gt), eval_fidelity_metrics(a01, gt)
        print(f"FINAL VAL [{vf.name}] BEFORE: {mb}", flush=True)
        print(f"FINAL VAL [{vf.name}] AFTER:  {ma}", flush=True)

        fidx = gt.shape[0] // 2
        _, _, H, W = gt.shape
        cy, cx = max(0, (H - 512) // 2), max(0, (W - 512) // 2)

        def _to_pil(t, gamma_lift=False):
            crop = t[fidx, :, cy:cy + 512, cx:cx + 512].clamp(0, 1)
            if gamma_lift:
                crop = crop.pow(0.55)
            return Image.fromarray(crop.permute(1, 2, 0).mul(255).round().to(torch.uint8).cpu().numpy())

        imb, ima, img = _to_pil(b01, boost_shadows), _to_pil(a01, boost_shadows), _to_pil(gt, boost_shadows)
        board = Image.new("RGB", (imb.width * 3, imb.height + 34), (18, 18, 18))
        board.paste(imb, (0, 34))
        board.paste(ima, (imb.width, 34))
        board.paste(img, (imb.width * 2, 34))
        draw = ImageDraw.Draw(board)
        suf = " [Shadow-Lift]" if boost_shadows else ""
        draw.text((12, 10), f"v8 Init ({mb['psnr_db']} dB | {mb['sharp_ratio']}x | r16 {mb['r16']}){suf}", fill=(255, 220, 140))
        draw.text((imb.width + 12, 10), f"v9 Post3D+GAN ({ma['psnr_db']} dB | {ma['sharp_ratio']}x | r16 {ma['r16']}){suf}", fill=(140, 255, 180))
        draw.text((imb.width * 2 + 12, 10), f"5B Video VAE GT (1.00x | Luma 0.0){suf}", fill=(220, 230, 255))
        board_path = args.out_dir / out_name
        board.save(board_path)
        _upload_gcs(args.gcs_bucket, args.gcs_prefix, board_path)

    _save_crop_board(val_files[0], "comparison_1to1_before_after_5bvae.png", boost_shadows=False)
    dark_vf = next((f for f in val_files if "dark_velvet" in f.name), val_files[-1])
    _save_crop_board(dark_vf, "comparison_1to1_dark_shadow_before_after_5bvae.png", boost_shadows=True)
    macro_vf = next((f for f in val_files if "macro_eye" in f.name), val_files[-1])
    _save_crop_board(macro_vf, "comparison_1to1_macro_iris_before_after_5bvae.png", boost_shadows=False)
    print("=== ALL DONE ===", flush=True)


if __name__ == "__main__":
    main()
