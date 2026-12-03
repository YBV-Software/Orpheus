//! Externalizable Top-80+ CLIP Visual Game Catalog, 1,000+ Steam/Twitch Game Title Dictionary,
//! smart ShadowPlay/OBS filename extractor, OCR matcher, and broad genre fallback ensembles.
//!
//! Stored and user-extensible at `%AppData%\Orpheus\games_catalog.json`.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

const MAX_CATALOG_BYTES: u64 = 4 * 1024 * 1024;
const MAX_CUSTOM_GAMES: usize = 32;

/// Single game or activity entry in `games_catalog.json` with CLIP visual prompts,
/// HUD OCR/transcript keywords, and executable/ShadowPlay filename aliases.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GameCatalogEntry {
    pub title: String,
    #[serde(default)]
    pub prompts: Vec<String>,
    #[serde(default)]
    pub hud_keywords: Vec<String>,
    #[serde(default)]
    pub aliases: Vec<String>,
}

/// On-disk JSON schema for `%AppData%\Orpheus\games_catalog.json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GameCatalogFile {
    pub version: u32,
    pub visual_games: Vec<GameCatalogEntry>,
    pub title_dictionary: Vec<String>,
}

/// Broad gameplay genre ensembles used as a clean CLIP fallback when no specific game title
/// passes the confidence margin (instead of forcing an unrelated game name).
pub const VOD_GENRE_ENSEMBLES: &[(&str, &[&str])] = &[
    (
        "FPS Shooter Gameplay",
        &[
            "first person shooter video game holding gun rifle with crosshair and ammo HUD",
            "tactical FPS combat game screenshot with health bar and weapon viewmodel",
        ],
    ),
    (
        "Racing / Driving Gameplay",
        &[
            "racing video game car driving on asphalt track or highway with speedometer HUD",
            "motorsport driving simulator cockpit or chase camera view on road",
        ],
    ),
    (
        "MOBA / Strategy Gameplay",
        &[
            "isometric top-down MOBA or real-time strategy video game map with units and bottom HUD",
            "top-down tactical strategy game with minimap in corner and ability icons",
        ],
    ),
    (
        "Horror / Survival Gameplay",
        &[
            "dark atmospheric horror survival video game indoors with flashlight and eerie shadows",
            "first person survival horror game in dark hallway or forest at night",
        ],
    ),
    (
        "Open World / RPG Gameplay",
        &[
            "third person open world action RPG adventure video game character exploring landscape",
            "fantasy or sci-fi role playing game with quest compass and health stamina bars",
        ],
    ),
];

fn entry(title: &str, prompts: &[&str], hud: &[&str], aliases: &[&str]) -> GameCatalogEntry {
    GameCatalogEntry {
        title: title.into(),
        prompts: prompts.iter().map(|s| (*s).to_string()).collect(),
        hud_keywords: hud.iter().map(|s| (*s).to_string()).collect(),
        aliases: aliases.iter().map(|s| (*s).to_string()).collect(),
    }
}

/// Built-in Top-85+ most-streamed games & stream activities with CLIP visual prompts,
/// HUD OCR keywords, and capture filename aliases.
///
/// The first 13 entries preserve the exact verified prompts for GTA V, Counter-Strike 2,
/// League of Legends, Valorant, Fortnite, Minecraft, Escape from Tarkov, F1 Racing,
/// Elden Ring, Apex Legends, Just Chatting, Reacting, and Live Coding.
pub fn builtin_visual_games() -> Vec<GameCatalogEntry> {
    vec![
        // --- Core 13 verified ensembles (exact prompts preserved) ---
        entry(
            "GTA V",
            &[
                "third person open world car driving in sunny city street with rectangular bottom-left minimap",
                "GTA 5 action crime game character walking in Los Santos city",
                "Grand Theft Auto V gameplay screenshot",
                "Grand Theft Auto 5 third person character with health and armor bars under minimap",
            ],
            &["los santos", "wasted", "busted", "mission passed", "grand theft auto", "gta v", "gta 5", "vinewood", "blaine county", "trevor", "franklin"],
            &["grand theft auto v", "grand theft auto 5", "grand theft auto", "gta v", "gta 5", "gtav", "gta5", "fivem"],
        ),
        entry(
            "Counter-Strike 2",
            &[
                "first person tactical shooter holding assault rifle or knife with round timer at top center",
                "Counter-Strike CS2 Mirage Dust2 Inferno map first person gun view",
                "CS2 competitive FPS gameplay screenshot",
                "first person tactical FPS with player avatars at top center and kill feed top right",
            ],
            &["counter-terrorists", "counter terrorists", "terrorists", "bomb has been planted", "cs2", "mirage", "dust2", "dust 2", "inferno", "anubis", "awp"],
            &["counter-strike 2", "counter strike 2", "counter strike", "cs2", "csgo"],
        ),
        entry(
            "League of Legends",
            &[
                "isometric top-down fantasy MOBA map Summoner's Rift with bottom-center ability icon bar and square minimap in bottom-right corner",
                "League of Legends champion with floating green health bar fighting minions in lane",
                "League of Legends PC gameplay HUD screenshot",
            ],
            &["summoner", "minions", "turret", "dragon", "baron", "pentakill", "first blood", "nexus", "quadra kill", "triple kill", "inhibitor", "rift herald", "league of legends"],
            &["league of legends (tm) client", "league of legends", "leagueclient", "lol", "лиги", "лига", "лигата"],
        ),
        entry(
            "Valorant",
            &[
                "first person tactical hero shooter with colorful abilities and spike round timer at top",
                "Valorant FPS gameplay holding vandal or phantom rifle",
                "Valorant stylized cartoon tactical shooter screenshot",
            ],
            &["spike planted", "spike defused", "flawless", "thrifty", "valorant", "vandal", "radiant"],
            &["valorant"],
        ),
        entry(
            "Fortnite",
            &[
                "third person colorful cartoon battle royale shooter building wood ramps outdoors",
                "Fortnite gameplay character with pickaxe and weapon slots bottom right",
                "Fortnite battle royale gameplay screenshot",
            ],
            &["victory royale", "eliminations", "storm shrinking", "fortnite", "battle bus"],
            &["fortnite"],
        ),
        entry(
            "Minecraft",
            &[
                "a screenshot of Minecraft",
                "Minecraft gameplay, low resolution",
                "streamer playing Minecraft",
                "blocky voxel game screenshot",
                "Minecraft with inventory hotbar",
                "first person blocky voxel sandbox game with pixelated grass trees and item hotbar at bottom",
                "Minecraft gameplay with heart health bar and hunger icons",
                "Minecraft voxel world screenshot",
            ],
            &["minecraft", "creeper", "ender dragon", "redstone", "crafting table"],
            &["minecraft", "майнкрафт", "маинкрафт"],
        ),
        entry(
            "The Binding of Isaac",
            &[
                "The Binding of Isaac top-down roguelike dungeon rooms hearts HUD",
                "playing The Binding of Isaac indie pixel roguelike game",
            ],
            &["the binding of isaac", "binding of isaac", "repentance", "afterbirth", "basement", "mom's heart", "devil room", "angel room", "isaac"],
            &["the binding of isaac", "binding of isaac", "tboi", "isaac", "айзак", "исаак"],
        ),
        entry(
            "Escape from Tarkov",
            &[
                "realistic dark gritty first person military survival shooter holding tactical rifle outdoors",
                "Escape from Tarkov FPS gameplay in forest or abandoned building",
                "Escape from Tarkov inventory loot stash and tactical shooter screenshot",
            ],
            &["escape from tarkov", "tarkov", "extraction", "scav", "pmc"],
            &["escape from tarkov", "tarkov", "escapefromtarkov"],
        ),
        entry(
            "F1 Racing",
            &[
                "Formula 1 open wheel race car cockpit view driving on asphalt racetrack with speed HUD",
                "F1 racing game broadcast camera on circuit with driver leaderboard on left",
                "Formula 1 racing simulator gameplay screenshot",
            ],
            &["fastest lap", "safety car", "pit lane", "formula 1"],
            &["f1 25", "f1 24", "f1 23", "f1 22", "f1 2021", "formula 1"],
        ),
        entry(
            "Elden Ring",
            &[
                "third person dark fantasy action RPG knight fighting boss with red health bar top left",
                "Elden Ring gameplay character with sword and shield in open fantasy landscape",
                "Elden Ring souls-like RPG gameplay screenshot",
            ],
            &["great enemy felled", "site of grace", "elden ring", "tarnished"],
            &["elden ring", "eldenring"],
        ),
        entry(
            "Apex Legends",
            &[
                "first person sci-fi battle royale shooter with futuristic rifle and squad shield bars bottom left",
                "Apex Legends gameplay with health shield bars and minimap top left",
                "Apex Legends battle royale FPS screenshot",
            ],
            &["apex champions", "ring closing", "squads left", "apex legends", "kill leader"],
            &["apex legends", "r5apex"],
        ),
        entry(
            "Just Chatting",
            &[
                "a streamer's webcam filling the whole screen",
                "a web browser window with a web page",
                "a desktop with open windows",
                "a youtube video playing in a browser",
            ],
            &["just chatting", "q&a", "catching up"],
            &["just chatting"],
        ),
        entry(
            "Reacting",
            &[
                "YouTube web browser window with video player title and comments sidebar on desktop",
                "watching a video inside Chrome browser with URL address bar and tabs",
                "desktop web browser social media feed or news article on computer screen",
            ],
            &["reacting", "watch this video", "tier list"],
            &["reacting"],
        ),
        entry(
            "Live Coding",
            &[
                "dark mode code editor IDE programming software on computer screen",
                "software developer terminal and source code text editor screenshot",
                "live coding programming tutorial screen capture",
            ],
            &["live coding", "pull request", "cargo test", "compiler"],
            &["live coding"],
        ),
        // --- Non-game sink classes (excluded from output chapters & game pruning, included in EM softmax) ---
        entry("Black Screen", &["a completely black screen"], &[], &[]),
        entry("Dark Loading", &["a dark loading screen"], &[], &[]),
        entry("Game Launcher", &["a game launcher or client menu with buttons"], &[], &[]),
        entry("Game Lobby", &["a game lobby with queue and menus"], &[], &[]),
        // --- Expanded Top-80+ Most-Streamed Games ---
        entry("Dota 2", &["isometric dark fantasy MOBA Dota 2 gameplay with bottom-left square minimap and hero portrait"], &["dota 2", "roshan", "radiant", "dire", "ancient"], &["dota 2", "dota2"]),
        entry("Rust", &["first person open world survival game Rust holding AK or rock with wood base and bottom-right health hunger bars"], &["rust", "tool cupboard", "sleeping bag", "sulfur"], &["rust", "rustclient"]),
        entry("Call of Duty: Warzone", &["first person military battle royale shooter Call of Duty Warzone with square minimap top left and armor plates"], &["warzone", "gulag", "loadout drop", "team wiped"], &["warzone", "call of duty warzone", "cod warzone"]),
        entry("Call of Duty", &["fast paced first person military shooter Call of Duty multiplayer gun view with killstreak HUD"], &["call of duty", "hardpoint", "domination", "uav ready"], &["call of duty", "black ops 6", "modern warfare"]),
        entry("Roblox", &["colorful blocky 3D character avatar Roblox game with top-left menu icon and chat box"], &["roblox", "robux", "obby"], &["roblox", "robloxplayerbeta"]),
        entry("Rocket League", &["arcade soccer game Rocket League with rocket powered cars chasing giant ball in glowing stadium and boost meter bottom right"], &["rocket league", "what a save", "overtime", "aerial goal"], &["rocket league", "rocketleague"]),
        entry("Dead by Daylight", &["dark horror asymmetrical survival game Dead by Daylight with four survivor status portraits on left and perk diamond bottom right"], &["dead by daylight", "generator", "bloodpoints", "entity"], &["dead by daylight", "dbd"]),
        entry("Cyberpunk 2077", &["first person neon futuristic sci-fi RPG Cyberpunk 2077 Night City street with red cyan HUD"], &["cyberpunk 2077", "night city", "netrunner", "cyberware"], &["cyberpunk 2077", "cyberpunk2077"]),
        entry("Baldur's Gate 3", &["isometric fantasy turn-based RPG Baldur's Gate 3 with party portraits left and spell action bar bottom"], &["baldur's gate", "initiative", "saving throw", "short rest"], &["baldurs gate 3", "bg3"]),
        entry("EA Sports FC 25", &["broadcast camera football soccer match EA Sports FC FIFA stadium pitch with scoreboard top left"], &["ea sports fc", "fifa", "kick off", "ultimate team"], &["ea sports fc", "fc 25", "fc 26", "fifa 24", "fifa 25"]),
        entry("World of Warcraft", &["third person fantasy MMORPG World of Warcraft character with multiple spell action bars at bottom and quest log right"], &["world of warcraft", "azeroth", "mythic", "hearthstone"], &["world of warcraft", "wow"]),
        entry("Path of Exile 2", &["isometric dark gothic action RPG Path of Exile 2 with red life orb left and blue mana orb right"], &["path of exile", "exalted orb", "waystone", "ascendancy"], &["path of exile 2", "poe 2", "poe2", "path of exile"]),
        entry("Overwatch 2", &["colorful sci-fi first person hero shooter Overwatch 2 with ultimate meter bottom center and objective payload top"], &["overwatch", "play of the game", "payload", "ultimate ready"], &["overwatch 2", "overwatch"]),
        entry("Rainbow Six Siege", &["tactical indoor first person shooter Rainbow Six Siege leaning around doorway with operator icons top center"], &["rainbow six", "opfor", "defuser", "reinforce"], &["rainbow six siege", "r6 siege", "rainbowsix"]),
        entry("PUBG: Battlegrounds", &["realistic military battle royale shooter PUBG with compass at top and alive counter top right"], &["winner winner chicken dinner", "pubg", "playzone"], &["pubg", "battlegrounds", "tslgame"]),
        entry("Helldivers 2", &["third person sci-fi co-op shooter Helldivers 2 fighting giant bugs or automatons with stratagem arrows top left"], &["helldivers", "super earth", "stratagem", "extraction"], &["helldivers 2", "helldivers2"]),
        entry("Lethal Company", &["stylized retro cel-shaded first person co-op horror Lethal Company inside industrial facility with green scanner"], &["lethal company", "quota", "scrap value", "ship leaving"], &["lethal company"]),
        entry("Phasmophobia", &["dark first person ghost hunting horror Phasmophobia holding EMF reader or flashlight inside suburban house"], &["phasmophobia", "emf level", "spirit box", "ghost orb"], &["phasmophobia"]),
        entry("Euro Truck Simulator 2", &["first person semi truck cabin driving on European highway with Route Advisor GPS bottom right"], &["euro truck simulator", "ets2", "speed limit"], &["euro truck simulator 2", "ets2", "eurotrucks2"]),
        entry("Assetto Corsa", &["realistic racing simulator Assetto Corsa cockpit view on racetrack with steering wheel and telemetry HUD"], &["assetto corsa", "lap time", "pitstop"], &["assetto corsa", "assetto corsa competizione", "acs"]),
        entry("Forza Horizon 5", &["open world arcade racing Forza Horizon 5 sports car driving in sunny Mexico with circular speedometer bottom right"], &["forza horizon", "skill chain", "horizon festival"], &["forza horizon 5", "forza horizon"]),
        entry("Red Dead Redemption 2", &["third person realistic Western cowboy riding horse in frontier landscape with circular minimap bottom left"], &["red dead redemption", "dead eye", "bounty", "valentine"], &["red dead redemption 2", "rdr2"]),
        entry("The Witcher 3", &["third person medieval fantasy RPG The Witcher 3 Geralt with two swords and circular minimap top right"], &["witcher", "novigrad", "gwent", "roach"], &["the witcher 3", "witcher 3", "witcher3"]),
        entry("Terraria", &["2D pixel art side-scrolling sandbox adventure Terraria with underground caves and top-left item hotbar"], &["terraria", "eye of cthulhu", "wall of flesh"], &["terraria"]),
        entry("Stardew Valley", &["2D colorful top-down pixel art farming RPG Stardew Valley crops cottage and clock box top right"], &["stardew valley", "pelican town", "energy"], &["stardew valley"]),
        entry("World of Tanks", &["third person armored tank battle World of Tanks with green aiming reticle and team tank list sides"], &["world of tanks", "penetration", "ricochet"], &["world of tanks", "wot"]),
        entry("War Thunder", &["realistic military tank or fighter plane combat War Thunder with aiming reticle and damage indicator bottom left"], &["war thunder", "target destroyed", "realistic battles"], &["war thunder", "aces"]),
        entry("Hearthstone", &["digital fantasy card game Hearthstone wooden game board with mana crystals and hero portraits"], &["hearthstone", "battlegrounds", "end turn"], &["hearthstone"]),
        entry("Teamfight Tactics", &["hexagonal auto-battler board Teamfight Tactics with champions fighting and gold shop at bottom"], &["teamfight tactics", "tft", "augment", "reroll"], &["teamfight tactics", "tft"]),
        entry("Marvel Rivals", &["third person stylized superhero team shooter Marvel Rivals with flashy abilities and ultimate gauge bottom right"], &["marvel rivals", "ko streak", "convoy"], &["marvel rivals"]),
        entry("Deadlock", &["third person stylized shooter MOBA Deadlock with lane troopers ziplines and souls counter"], &["deadlock", "patron", "souls", "mid boss"], &["deadlock"]),
        entry("Destiny 2", &["first person sci-fi looter shooter Destiny 2 holding futuristic gun with super bar bottom left and radar top left"], &["destiny 2", "guardian down", "vanguard", "crucible"], &["destiny 2", "destiny2"]),
        entry("Warframe", &["fast third person sci-fi ninja action shooter Warframe inside spaceship corridor with shield and energy HUD"], &["warframe", "tenno", "extraction", "orokin"], &["warframe"]),
        entry("Genshin Impact", &["colorful anime cel-shaded open world action RPG Genshin Impact with four character portraits on right"], &["genshin impact", "primogems", "elemental burst", "teyvat"], &["genshin impact"]),
        entry("Honkai: Star Rail", &["anime sci-fi turn-based RPG Honkai Star Rail with character action order top left and skill buttons bottom right"], &["honkai star rail", "trailblaze", "warp"], &["honkai star rail", "star rail"]),
        entry("Wuthering Waves", &["anime open world action RPG Wuthering Waves with stylish combat and resonator party on right"], &["wuthering waves", "resonance", "echo"], &["wuthering waves"]),
        entry("Palworld", &["colorful open world survival creature-catching game Palworld with pals fighting alongside player"], &["palworld", "pal sphere", "syndicate"], &["palworld"]),
        entry("Valheim", &["Viking third person low-poly survival game Valheim in misty forest or wooden longhouse with food icons bottom left"], &["valheim", "resting", "you are being hunted"], &["valheim"]),
        entry("DayZ", &["realistic post-apocalyptic open world survival game DayZ in rural Eastern Europe with hunger thirst icons bottom right"], &["dayz", "you are dead", "chernarus"], &["dayz"]),
        entry("ARK: Survival Evolved", &["first person dinosaur survival game ARK on tropical beach or jungle with status icons right side"], &["ark survival", "tamed", "engram"], &["ark survival", "ark ascended"]),
        entry("Sea of Thieves", &["stylized cartoon pirate first person sailing adventure Sea of Thieves on wooden galleon ship in turquoise ocean"], &["sea of thieves", "gold hoarders", "kraken"], &["sea of thieves"]),
        entry("Among Us", &["2D cartoon top-down social deduction game Among Us colorful astronaut beans inside spaceship"], &["among us", "impostor", "emergency meeting", "crewmate"], &["among us"]),
        entry("Fall Guys", &["bright colorful cartoon obstacle course battle royale Fall Guys bean characters racing"], &["fall guys", "qualified", "eliminated"], &["fall guys"]),
        entry("R.E.P.O.", &["co-op physics horror game R.E.P.O. cute googly-eyed robot characters carrying loot in dark mansion"], &["r.e.p.o.", "extraction point", "valuables"], &["r e p o", "repo"]),
        entry("Schedule I", &["stylized first person indie crime simulator Schedule I walking through small town streets with task list"], &["schedule i", "schedule 1", "hyland point"], &["schedule i", "schedule 1"]),
        entry("Monster Hunter Wilds", &["third person action RPG Monster Hunter hunting giant monster in open wilderness with sharpness gauge top left"], &["monster hunter", "quest complete", "palico"], &["monster hunter wilds", "monster hunter world", "monster hunter"]),
        entry("Kingdom Come: Deliverance II", &["realistic first person medieval RPG Kingdom Come Deliverance sword combat and compass at top"], &["kingdom come", "bohemia", "reputation"], &["kingdom come deliverance", "kcd2"]),
        entry("Black Myth: Wukong", &["cinematic third person Chinese mythology action RPG Monkey King staff combat against giant boss"], &["black myth wukong", "destined one", "gourd"], &["black myth wukong", "wukong"]),
        entry("Dark Souls III", &["dark gothic third person action RPG Dark Souls knight rolling and fighting boss with Estus flask bottom left"], &["dark souls", "bonfire lit", "heir of fire"], &["dark souls 3", "dark souls iii", "dark souls"]),
        entry("Hollow Knight", &["hand-drawn 2D dark atmospheric Metroidvania Hollow Knight bug knight with soul vessel top left"], &["hollow knight", "hallownest", "geo"], &["hollow knight"]),
        entry("Hades", &["isometric hand-painted Greek mythology roguelike Hades slashing enemies with neon boons"], &["hades", "boon", "tartarus", "underworld"], &["hades", "hades ii", "hades 2"]),
        entry("Balatro", &["retro CRT poker roguelike deckbuilder Balatro playing cards with neon jokers at top and chip score left"], &["balatro", "mult", "blind", "ante"], &["balatro"]),
        entry("Factorio", &["top-down 2D industrial factory automation game Factorio conveyor belts inserters and assemblers"], &["factorio", "research complete", "biters"], &["factorio"]),
        entry("Satisfactory", &["first person 3D colorful sci-fi factory building game Satisfactory with conveyor belts on alien planet"], &["satisfactory", "ficsit", "space elevator"], &["satisfactory"]),
        entry("Civilization VI", &["hexagonal turn-based 4X strategy map Civilization with cities units and yield bar at top"], &["civilization", "next turn", "wonder"], &["civilization vi", "civilization vii", "civ 6", "civ 7"]),
        entry("Age of Empires IV", &["isometric medieval real-time strategy Age of Empires armies villagers and castles with minimap bottom right"], &["age of empires", "feudal age", "castle age"], &["age of empires", "aoe4", "aoe2"]),
        entry("StarCraft II", &["isometric sci-fi real-time strategy StarCraft II marines zerglings protoss base with minimap bottom left"], &["starcraft", "minerals", "vespene gas", "supply depot"], &["starcraft 2", "starcraft ii"]),
        entry("Street Fighter 6", &["2D side-view fighting game Street Fighter 6 two fighters with yellow health bars and Drive Gauge at top"], &["street fighter", "k.o.", "drive impact", "perfect parry"], &["street fighter 6", "sf6"]),
        entry("Tekken 8", &["3D side-view martial arts fighting game Tekken 8 with red health bars and Heat gauge at top"], &["tekken 8", "tekken", "rage art", "great"], &["tekken 8", "tekken"]),
        entry("Mortal Kombat 1", &["cinematic 2D fighting game Mortal Kombat two warriors in arena with health bars at top"], &["mortal kombat", "fatality", "finish him", "flawless victory"], &["mortal kombat 1", "mortal kombat", "mk1"]),
        entry("NBA 2K", &["broadcast camera indoor basketball game NBA 2K court players and scorebug at bottom"], &["nba 2k", "shot clock", "mycareer"], &["nba 2k25", "nba 2k24", "nba 2k"]),
        entry("iRacing", &["realistic cockpit racing simulator iRacing formula or GT car on motorsport circuit with relative black box"], &["iracing", "incident", "irating"], &["iracing"]),
        entry("BeamNG.drive", &["realistic soft-body vehicle crash physics driving game BeamNG.drive car on road with tachometer bottom right"], &["beamng", "beamng.drive"], &["beamng", "beamng drive"]),
        entry("Skyrim", &["first person medieval fantasy RPG Skyrim snowy mountains holding sword or spell with compass at top"], &["skyrim", "dragonborn", "whiterun", "fus ro dah"], &["skyrim", "elder scrolls v"]),
        entry("Fallout 4", &["first person post-apocalyptic retro-futuristic RPG Fallout wasteland with green HUD compass bottom"], &["fallout", "pip-boy", "v.a.t.s.", "vault-tec"], &["fallout 4", "fallout 76", "fallout"]),
        entry("Resident Evil 4", &["third person dark survival horror Resident Evil Leon aiming gun in eerie village with ammo HUD bottom right"], &["resident evil", "umbrella", "typewriter"], &["resident evil 4", "resident evil", "re4"]),
        entry("Left 4 Dead 2", &["first person co-op zombie shooter Left 4 Dead holding shotgun with four survivor health bars at bottom"], &["left 4 dead", "safe room", "tank", "witch"], &["left 4 dead 2", "l4d2"]),
        entry("Garry's Mod", &["first person Source engine sandbox game Garry's Mod holding blue physics gun in custom map"], &["garry's mod", "gmod", "darkrp", "prop hunt"], &["garrys mod", "gmod"]),
        entry("Project Zomboid", &["isometric zombie survival game Project Zomboid with moodle icons top right and inventory panel"], &["project zomboid", "this is how you died", "moodles"], &["project zomboid", "zomboid"]),
        entry("Deep Rock Galactic", &["first person stylized sci-fi dwarf co-op mining shooter Deep Rock Galactic inside glowing dark cave"], &["deep rock galactic", "rock and stone", "morkite"], &["deep rock galactic", "drg"]),
        entry("The Finals", &["fast destructible arena first person shooter The Finals bright modern city with cashout vault objective"], &["the finals", "cashout", "team wipe"], &["the finals"]),
        entry("Hunt: Showdown", &["gritty 1895 dark bayou first person extraction shooter Hunt Showdown holding revolver or rifle"], &["hunt showdown", "banishing", "bounty token"], &["hunt showdown"]),
        entry("Ready or Not", &["realistic SWAT tactical indoor first person shooter Ready or Not clearing dark rooms with laser sight"], &["ready or not", "toc", "suspect", "bring order to chaos"], &["ready or not"]),
        entry("Bodycam", &["ultra-realistic shaky fisheye body-camera tactical first person shooter Bodycam with timestamp top right"], &["bodycam", "axon", "rec"], &["bodycam"]),
        entry("Arc Raiders", &["third person retro-futuristic sci-fi extraction shooter Arc Raiders fighting mechanical drones outdoors"], &["arc raiders", "raiders", "speranza"], &["arc raiders"]),
        entry("Battlefield 2042", &["large scale modern military first person shooter Battlefield with vehicles capture flags and minimap bottom left"], &["battlefield", "conquest", "sector secured"], &["battlefield 2042", "battlefield 1", "battlefield v", "battlefield"]),
        entry("Hell Let Loose", &["realistic World War II large scale first person shooter Hell Let Loose in European countryside"], &["hell let loose", "garrison", "outpost"], &["hell let loose"]),
        entry("Old School RuneScape", &["retro low-poly isometric fantasy MMORPG Old School RuneScape with brown stone inventory interface bottom right"], &["runescape", "osrs", "grand exchange", "slayer"], &["old school runescape", "runescape", "osrs"]),
        entry("Final Fantasy XIV", &["third person fantasy MMORPG Final Fantasy XIV with hotbars party list and quest tracker"], &["final fantasy xiv", "ffxiv", "eorzea", "duty finder"], &["final fantasy xiv", "ffxiv", "ff14"]),
        entry("Diablo IV", &["isometric dark gothic action RPG Diablo IV fighting demons with red health globe and blue resource globe"], &["diablo", "sanctuary", "nightmare dungeon"], &["diablo iv", "diablo 4", "diablo"]),
        entry("Geometry Dash", &["2D neon geometric rhythm platformer Geometry Dash cube jumping over spikes"], &["geometry dash", "attempt"], &["geometry dash"]),
        entry("osu!", &["2D anime rhythm game osu! clicking numbered glowing hit circles with combo counter bottom left"], &["osu!", "300", "full combo"], &["osu", "osu!"]),
        entry("Subnautica", &["first person underwater alien ocean survival Subnautica swimming among glowing coral with oxygen meter bottom left"], &["subnautica", "oxygen", "seamoth", "cyclops"], &["subnautica"]),
        entry("VRChat", &["first person social VR 3D anime avatars hanging out in colorful virtual world"], &["vrchat"], &["vrchat"]),
    ]
}

/// Compact newline-separated dictionary of 1,000+ popular Steam, Twitch, console, and indie game
/// titles for fast word-boundary-safe filename & Windows WinRT OCR matching.
///
/// Format: `Canonical Title` or `Canonical Title|alias1|alias2`.
pub const BUILTIN_GAME_TITLES_RAW: &str = "\
Grand Theft Auto V|GTA V|GTA 5|GTAV|GTA5|FiveM
Counter-Strike 2|CS2|CSGO|Counter-Strike
League of Legends|LeagueClient|League of Legends (TM) Client|LoL
Valorant
Fortnite
Minecraft
Escape from Tarkov|Tarkov|EscapeFromTarkov
Apex Legends|r5apex
Dota 2|Dota2
Rust|RustClient
Call of Duty: Warzone|Warzone|COD Warzone
Call of Duty: Black Ops 6|Black Ops 6|BO6
Call of Duty: Modern Warfare III|Modern Warfare 3|MW3
Call of Duty: Modern Warfare II|Modern Warfare 2|MW2
Call of Duty: Black Ops Cold War|Cold War
Call of Duty: Black Ops III|Black Ops 3|BO3
Call of Duty: Black Ops II|Black Ops 2
Call of Duty: Modern Warfare
Call of Duty: World at War
Call of Duty: Vanguard
Roblox|RobloxPlayerBeta
Rocket League|RocketLeague
Dead by Daylight|DBD
Cyberpunk 2077|Cyberpunk2077
Baldur's Gate 3|Baldurs Gate 3|BG3
EA Sports FC 25|FC 25|EA FC 25
EA Sports FC 26|FC 26|EA FC 26
EA Sports FC 24|FC 24|EA FC 24
FIFA 23
FIFA 22
World of Warcraft|WoW
Path of Exile 2|PoE 2|PoE2
Path of Exile|PoE
Overwatch 2|Overwatch
Tom Clancy's Rainbow Six Siege|Rainbow Six Siege|R6 Siege|RainbowSix
PUBG: Battlegrounds|PUBG|TslGame
Helldivers 2|Helldivers2
Lethal Company
Phasmophobia
Euro Truck Simulator 2|ETS2|eurotrucks2
American Truck Simulator|ATS
Assetto Corsa|AssettoCorsa
Assetto Corsa Competizione|ACC
Assetto Corsa EVO
Forza Horizon 5|ForzaHorizon5
Forza Horizon 4
Forza Motorsport
Red Dead Redemption 2|RDR2
Red Dead Redemption
Red Dead Online
The Witcher 3: Wild Hunt|The Witcher 3|Witcher 3|witcher3
The Witcher 2
The Witcher
Terraria
Stardew Valley
World of Tanks|WoT
World of Warships|WoWS
War Thunder
Hearthstone
Teamfight Tactics|TFT
Marvel Rivals
Deadlock
Destiny 2|Destiny2
Warframe
Genshin Impact
Honkai: Star Rail|Star Rail
Zenless Zone Zero|ZZZ
Wuthering Waves
Palworld
Valheim
DayZ
ARK: Survival Evolved|ARK Survival
ARK: Survival Ascended|ARK Ascended
Sea of Thieves
Among Us
Fall Guys
Content Warning
R.E.P.O.
Schedule I|Schedule 1
Monster Hunter Wilds
Monster Hunter: World|Monster Hunter World
Monster Hunter Rise
Kingdom Come: Deliverance II|Kingdom Come Deliverance 2|KCD2
Kingdom Come: Deliverance|KCD
Black Myth: Wukong|Wukong
Elden Ring|EldenRing
Elden Ring Nightreign
Dark Souls III|Dark Souls 3
Dark Souls II|Dark Souls 2
Dark Souls: Remastered|Dark Souls
Sekiro: Shadows Die Twice|Sekiro
Bloodborne
Demon's Souls|Demons Souls
Armored Core VI|Armored Core 6
Hollow Knight
Hollow Knight: Silksong|Silksong
Hades
Hades II|Hades 2
Slay the Spire
Slay the Spire 2
Balatro
Factorio
Satisfactory
Cities: Skylines II|Cities Skylines 2
Cities: Skylines|Cities Skylines
Sid Meier's Civilization VII|Civilization VII|Civ 7
Sid Meier's Civilization VI|Civilization VI|Civ 6
Sid Meier's Civilization V|Civilization V|Civ 5
Age of Empires IV|AoE4
Age of Empires II: Definitive Edition|Age of Empires II|AoE2
Age of Mythology: Retold|Age of Mythology
StarCraft II|StarCraft 2
StarCraft: Remastered|StarCraft
Warcraft III: Reforged|Warcraft 3
Street Fighter 6|SF6
Street Fighter V
Tekken 8
Tekken 7
Mortal Kombat 1|MK1
Mortal Kombat 11|MK11
Mortal Kombat X
Guilty Gear Strive
Dragon Ball: Sparking! ZERO|Sparking Zero
Dragon Ball FighterZ
Dragon Ball Z: Kakarot
Dragon Ball Xenoverse 2
Super Smash Bros. Ultimate|Smash Ultimate
Super Smash Bros. Melee|Smash Melee
Brawlhalla
MultiVersus
NBA 2K25
NBA 2K24
NBA 2K23
Madden NFL 25
Madden NFL 24
EA Sports College Football 25
NHL 25
MLB The Show 24
WWE 2K24
WWE 2K25
UFC 5
F1 25
F1 24
F1 23
F1 22
F1 Manager 2024
iRacing
Gran Turismo 7|GT7
BeamNG.drive|BeamNG
DiRT Rally 2.0|Dirt Rally 2
EA Sports WRC
WRC Generations
Need for Speed Unbound|NFS Unbound
Need for Speed Heat|NFS Heat
Need for Speed Most Wanted
The Crew Motorfest
The Crew 2
Trackmania
Mario Kart 8 Deluxe|Mario Kart 8
F-Zero 99
Wreckfest
SnowRunner
MudRunner
Expeditions: A MudRunner Game
CarX Drift Racing Online
CarX Street
My Summer Car
The Long Drive
Drive Beyond Horizons
Pacific Drive
No Man's Sky|No Mans Sky
Starfield
Fallout 4
Fallout 76
Fallout: New Vegas|Fallout New Vegas
Fallout 3
The Elder Scrolls V: Skyrim|Skyrim
The Elder Scrolls IV: Oblivion|Oblivion
The Elder Scrolls IV: Oblivion Remastered
The Elder Scrolls III: Morrowind|Morrowind
The Elder Scrolls Online|ESO
Resident Evil 4|RE4
Resident Evil 2|RE2
Resident Evil 3|RE3
Resident Evil Village|RE8
Resident Evil 7|RE7
Resident Evil 5
Resident Evil 6
Silent Hill 2
Alan Wake 2
Alan Wake
Control
Outlast
Outlast 2
The Outlast Trials
Five Nights at Freddy's|FNAF
Five Nights at Freddy's: Security Breach
Poppy Playtime
Amnesia: The Bunker
Amnesia: The Dark Descent
SOMA
Alien: Isolation
Dead Space
The Callisto Protocol
Until Dawn
The Quarry
Dark Pictures Anthology
Little Nightmares
Little Nightmares II
Inside
Limbo
Bramble: The Mountain King
Visage
Madison
Layers of Fear
Signalis
Crow Country
Mouthwashing
Buckshot Roulette
Inscryption
Pony Island
Doki Doki Literature Club
Omori
Undertale
Deltarune
OneShot
Cuphead
Celeste
Ori and the Will of the Wisps
Ori and the Blind Forest
Dead Cells
Blasphemous
Blasphemous 2
Nine Sols
Animal Well
Tunic
Outer Wilds
Return of the Obra Dinn
Case of the Golden Idol
Firewatch
What Remains of Edith Finch
Life is Strange
Life is Strange: True Colors
Detroit: Become Human
Heavy Rain
Beyond: Two Souls
The Walking Dead
The Wolf Among Us
Tales from the Borderlands
A Way Out
It Takes Two
Split Fiction
Brothers: A Tale of Two Sons
Unravel Two
Overcooked! 2|Overcooked 2
Overcooked! All You Can Eat
PlateUp!
Moving Out 2
Human: Fall Flat|Human Fall Flat
Gang Beasts
Party Animals
Pummel Party
Pico Park
Pico Park 2
Stick Fight: The Game
Rounds
SpiderHeck
Duck Game
Ultimate Chicken Horse
SpeedRunners
Golf With Your Friends
Golf It!
Supermarket Simulator
TCG Card Shop Simulator
Internet Cafe Simulator 2
Gas Station Simulator
PowerWash Simulator
House Flipper 2
House Flipper
PC Building Simulator 2
PC Building Simulator
Thief Simulator 2
Cooking Simulator
Car Mechanic Simulator 2021
Farming Simulator 25
Farming Simulator 22
Lawn Mowing Simulator
Microsoft Flight Simulator 2024|MSFS 2024
Microsoft Flight Simulator|MSFS
DCS World
X-Plane 12
Kerbal Space Program
Kerbal Space Program 2
Space Engineers
Trailmakers
Scrap Mechanic
Besiege
Teardown
People Playground
Poly Bridge 3
Poly Bridge 2
Mini Motorways
Mini Metro
Dorfromantik
Townscaper
Tiny Glade
Unpacking
A Little to the Left
Dave the Diver
Dredge
Cult of the Lamb
Vampire Survivors
Brotato
Halls of Torment
Soulstone Survivors
Deep Rock Galactic: Survivor
20 Minutes Till Dawn
Binding of Isaac: Rebirth|Binding of Isaac
Enter the Gungeon
Nuclear Throne
Noita
Spelunky 2
Spelunky
Risk of Rain 2
Risk of Rain Returns
Gunfire Reborn
Roboquest
Ravenswatch
Curse of the Dead Gods
Skul: The Hero Slayer
Wizard of Legend
Returnal
Remnant II|Remnant 2
Remnant: From the Ashes
Lies of P
Lords of the Fallen
Nioh 2
Nioh
Wo Long: Fallen Dynasty
Rise of the Ronin
Stellar Blade
Ghost of Tsushima
God of War Ragnarök|God of War Ragnarok
God of War
Marvel's Spider-Man 2|Spider-Man 2
Marvel's Spider-Man Remastered|Spider-Man
Marvel's Spider-Man: Miles Morales|Miles Morales
Horizon Forbidden West
Horizon Zero Dawn
The Last of Us Part II|Last of Us 2
The Last of Us Part I|Last of Us
Uncharted 4
Uncharted: Legacy of Thieves
Ratchet & Clank: Rift Apart
Astro Bot
Sackboy: A Big Adventure
Days Gone
Death Stranding
Metal Gear Solid V|MGSV
Metal Gear Solid Delta
Metal Gear Rising: Revengeance
Devil May Cry 5|DMC5
Bayonetta 3
NieR: Automata|Nier Automata
NieR Replicant
Final Fantasy XVI|FF16
Final Fantasy VII Rebirth|FF7 Rebirth
Final Fantasy VII Remake|FF7 Remake
Final Fantasy XIV|FFXIV|FF14
Final Fantasy XV|FF15
Final Fantasy X
Kingdom Hearts III
Persona 5 Royal|Persona 5
Persona 3 Reload|Persona 3
Persona 4 Golden|Persona 4
Metaphor: ReFantazio|Metaphor ReFantazio
Shin Megami Tensei V
Like a Dragon: Infinite Wealth
Yakuza: Like a Dragon
Yakuza 0
Like a Dragon Gaiden
Judgment
Lost Judgment
Dragon Quest XI
Octopath Traveler II
Octopath Traveler
Triangle Strategy
Fire Emblem: Three Houses
Fire Emblem Engage
Xenoblade Chronicles 3
The Legend of Zelda: Tears of the Kingdom|Tears of the Kingdom
The Legend of Zelda: Breath of the Wild|Breath of the Wild
Super Mario Odyssey
Super Mario Bros. Wonder
Super Mario 64
Super Mario Maker 2
Luigi's Mansion 3
Splatoon 3
Animal Crossing: New Horizons|Animal Crossing
Pokemon Scarlet and Violet|Pokemon Scarlet|Pokemon Violet
Pokemon Legends: Arceus
Pokemon Unite
Pokemon Showdown
Pokemon TCG Pocket
Pikmin 4
Metroid Dread
Metroid Prime Remastered
Kirby and the Forgotten Land
Donkey Kong Country: Tropical Freeze
Left 4 Dead 2|L4D2
Left 4 Dead
Portal 2
Portal
Half-Life 2
Half-Life: Alyx|Half-Life Alyx
Half-Life
Black Mesa
Team Fortress 2|TF2
Garry's Mod|Garrys Mod|GMod
Counter-Strike 1.6|CS 1.6
Counter-Strike: Source|CS Source
Day of Defeat: Source
Insurgency: Sandstorm
Insurgency
Squad
Squad 44
Hell Let Loose
Arma 3
Arma Reforger
Ready or Not
Six Days in Fallujah
Ground Branch
Zero Hour
Bodycam
Gray Zone Warfare
Arena Breakout: Infinite|Arena Breakout
Delta Force
Arc Raiders
The Finals
XDefiant
Splitgate
Splitgate 2
Halo Infinite
Halo: The Master Chief Collection|Halo MCC
Halo Reach
Halo 3
Titanfall 2
Battlefield 2042|BF2042
Battlefield V|BFV
Battlefield 1|BF1
Battlefield 4|BF4
Battlefield 3
BattleBit Remastered|BattleBit
Enlisted
Planetside 2
Star Wars Battlefront II|Battlefront 2
Star Wars Jedi: Survivor|Jedi Survivor
Star Wars Jedi: Fallen Order|Jedi Fallen Order
Star Wars Outlaws
Hogwarts Legacy
Gotham Knights
Batman: Arkham Knight|Arkham Knight
Batman: Arkham City|Arkham City
Batman: Arkham Asylum
Suicide Squad: Kill the Justice League
Middle-earth: Shadow of War|Shadow of War
Middle-earth: Shadow of Mordor
Assassin's Creed Shadows|AC Shadows
Assassin's Creed Mirage|AC Mirage
Assassin's Creed Valhalla|AC Valhalla
Assassin's Creed Odyssey|AC Odyssey
Assassin's Creed Origins|AC Origins
Assassin's Creed Unity
Assassin's Creed IV: Black Flag|Black Flag
Assassin's Creed II
Far Cry 6
Far Cry 5
Far Cry 4
Far Cry 3
Watch Dogs: Legion
Watch Dogs 2
Watch Dogs
Tom Clancy's The Division 2|The Division 2
Tom Clancy's The Division
Tom Clancy's Ghost Recon Breakpoint
Tom Clancy's Ghost Recon Wildlands
Splinter Cell: Blacklist
For Honor
Skull and Bones
Avatar: Frontiers of Pandora
Prince of Persia: The Lost Crown
Rayman Legends
Anno 1800
Trackmania Nations Forever
Grand Theft Auto IV|GTA IV|GTA 4
Grand Theft Auto: San Andreas|GTA San Andreas
Grand Theft Auto: Vice City|GTA Vice City
Grand Theft Auto III
Bully: Scholarship Edition
L.A. Noire
Max Payne 3
Mafia: Definitive Edition|Mafia 1
Mafia II|Mafia 2
Mafia III
Sleeping Dogs
Saints Row
Saints Row: The Third
Just Cause 4
Just Cause 3
Mad Max
Dying Light 2
Dying Light
Dead Island 2
Dead Island
State of Decay 2
Days of War
7 Days to Die
Project Zomboid|Zomboid
The Forest
Sons of the Forest
Green Hell
Stranded Deep
Raft
Subnautica
Subnautica: Below Zero
Grounded
Smalland
Enshrouded
V Rising
Conan Exiles
SCUM
Miscreated
Unturned
Don't Starve Together|Dont Starve Together
Don't Starve
Oxygen Not Included
RimWorld
Dwarf Fortress
Kenshi
Mount & Blade II: Bannerlord|Bannerlord
Mount & Blade: Warband|Warband
Chivalry 2
Mordhau
Holdfast: Nations At War
Foxhole
Barotrauma
Space Station 14
SS13
FTL: Faster Than Light
Into the Breach
Darkest Dungeon II|Darkest Dungeon 2
Darkest Dungeon
XCOM 2
XCOM: Enemy Unknown
Phoenix Point
Battle Brothers
Wartales
Jagged Alliance 3
Wasteland 3
Divinity: Original Sin 2|DOS2
Pillars of Eternity II
Pathfinder: Wrath of the Righteous
Warhammer 40,000: Space Marine 2|Space Marine 2
Warhammer 40,000: Darktide|Darktide
Warhammer: Vermintide 2|Vermintide 2
Warhammer 40,000: Rogue Trader|Rogue Trader
Total War: WARHAMMER III|Total War Warhammer 3
Total War: ROME II|Total War Rome 2
Total War: THREE KINGDOMS
Total War: SHOGUN 2
Total War: MEDIEVAL II
Crusader Kings III|CK3
Europa Universalis IV|EU4
Hearts of Iron IV|HOI4
Stellaris
Victoria 3
Manor Lords
Frostpunk 2
Frostpunk
Timberborn
Against the Storm
Banished
Farthest Frontier
Stronghold Crusader
Stronghold: Definitive Edition
Company of Heroes 3
Company of Heroes 2
Command & Conquer Remastered
Command & Conquer: Generals
Red Alert 2
Supreme Commander: Forged Alliance
Beyond All Reason
Tempest Rising
Broken Arrow
WARNO
Wargame: Red Dragon
Steel Division 2
Men of War II
Gates of Hell: Ostfront
World in Conflict
Homeworld 3
Sins of a Solar Empire II
Dune: Spice Wars
Northgard
They Are Billions
Diplomacy is Not an Option
Bloons TD 6|BTD6
Bloons TD Battles 2
Plants vs. Zombies
Kingdom Rush
Orcs Must Die! 3
Sanctum 2
Dungeon Defenders
Old School RuneScape|OSRS
RuneScape
Albion Online
Final Fantasy XI
Guild Wars 2|GW2
Black Desert Online|BDO
Lost Ark
New World: Aeternum|New World
Throne and Liberty
MapleStory
Tibia
EVE Online
Star Citizen
Elite Dangerous
Star Trek Online
Star Wars: The Old Republic|SWTOR
Lord of the Rings Online|LOTRO
Dofus
Wakfu
Metin2
Lineage 2
Aion
Blade & Soul
Tera
Phantasy Star Online 2
Tower of Fantasy
Blue Protocol
Palia
Sky: Children of the Light
VRChat
Rec Room
Second Life
IMVU
Habbo
Club Penguin
Wizard101
Pirate101
Diablo IV|Diablo 4
Diablo III|Diablo 3
Diablo II: Resurrected|Diablo 2
Diablo Immortal
Last Epoch
Grim Dawn
Torchlight II
Torchlight: Infinite
Titan Quest
Lost Epoch
Wolcen
Minecraft Dungeons
Minecraft Legends
Hytale
Vintage Story
Core Keeper
Necesse
Starbound
No Man's Land
Astroneer
ASTRONEER
Planet Crafter
The Planet Crafter
Dyson Sphere Program
Captain of Industry
Shapez 2
Shapez
Foundry
Techtonica
Hydroneer
Stationeers
Hardspace: Shipbreaker
Voices of the Void
Shadows of Doubt
Papers, Please
Beholder
Not For Broadcast
Contraban Police|Contraband Police
Police Simulator: Patrol Officers
Firefighting Simulator
Construction Simulator
Train Sim World 5
Train Sim World 4
Derail Valley
FlightGear
SimplePlanes
Stormworks: Build and Rescue
From the Depths
Barotrauma
Submarine Simulator
UBOAT
Silent Hunter III
Sea Power
Cold Waters
Digital Combat Simulator
IL-2 Sturmovik
Ace Combat 7
Project Wingman
Star Wars: Squadrons
Chorus
Everspace 2
Freelancer
X4: Foundations
Avorion
Cosmoteer
Empyrion
Dual Universe
Payday 3
Payday 2
Crime Boss: Rockay City
GTFO
Back 4 Blood
World War Z
Killing Floor 2
Killing Floor 3
Deep Rock Galactic|DRG
Aliens: Fireteam Elite
Starship Troopers: Extermination
Earth Defense Force 6
Sniper Elite 5
Sniper Elite 4
Sniper Ghost Warrior Contracts 2
Hitman World of Assassination|Hitman 3|Hitman
Dishonored 2
Dishonored
Prey
Deathloop
Deus Ex: Mankind Divided
Deus Ex: Human Revolution
System Shock
BioShock Infinite
BioShock 2
BioShock
Metro Exodus
Metro: Last Light
Metro 2033
S.T.A.L.K.E.R. 2: Heart of Chornobyl|STALKER 2|S.T.A.L.K.E.R. 2
S.T.A.L.K.E.R.: Shadow of Chernobyl|STALKER Anomaly|STALKER Gamma
Chernobylite
Atomic Heart
Wolfenstein II: The New Colossus
Wolfenstein: The New Order
DOOM Eternal|Doom Eternal
DOOM: The Dark Ages
DOOM
Quake Champions
Quake Live
ULTRAKILL
DUSK
AMID EVIL
Turbo Overkill
Trepang2
Severed Steel
Ghostrunner 2
Ghostrunner
Mirror's Edge Catalyst
Mirror's Edge
Neon White
Superhot
SUPERHOT: Mind Control Delete
Hotline Miami
Hotline Miami 2
Katana ZERO
My Friend Pedro
Sifu
Absolver
Sleeping Dogs
Streets of Rage 4
Teenage Mutant Ninja Turtles: Shredder's Revenge
Castle Crashers
BattleBlock Theater
Alien Hominid
Scott Pilgrim vs. The World
River City Girls
Shovel Knight
The Messenger
Sea of Stars
Chained Echoes
CrossCode
Hyper Light Drifter
Tunic
Death's Door
Eastward
Dave the Diver
Moonlighter
Graveyard Keeper
My Time at Sandrock
My Time at Portia
Coral Island
Sun Haven
Roots of Pacha
Slime Rancher 2
Slime Rancher
Dinkum
Fields of Mistria
Disney Dreamlight Valley
Animal Crossing
Story of Seasons
Rune Factory 5
Harvest Moon
Two Point Hospital
Two Point Campus
Two Point Museum
Planet Zoo
Planet Coaster 2
Planet Coaster
Jurassic World Evolution 2
RollerCoaster Tycoon 2
Parkitect
Prison Architect
RimWorld
Tropico 6
Surviving Mars
Surviving the Aftermath
Endzone
Ixion
Frostpunk
Anno 1404
Caesar III
Pharaoh: A New Era
Zeus + Poseidon
Evil Genius 2
Dungeon Keeper 2
War for the Overworld
Football Manager 2024|FM24
Football Manager 2025|FM25
Out of the Park Baseball 25
Motorsport Manager
Pro Cycling Manager
Tennis Elbow 4
TopSpin 2K25
PGA Tour 2K23
EA Sports PGA Tour
Skate 3
Session: Skate Sim
Skater XL
Tony Hawk's Pro Skater 1 + 2|THPS
Riders Republic
Steep
Descenders
Lonely Mountains: Downhill
Shredders
SSX Tricky
Rocket Racing
Trackmania Turbo
Hot Wheels Unleashed 2
Burnout Paradise
FlatOut 2
Split/Second
Blur
Midnight Club
Juiced
Test Drive Unlimited Solar Crown
Live for Speed
rFactor 2
Automobilista 2
RaceRoom Racing Experience
Le Mans Ultimate
Richard Burns Rally
Art of Rally
Inertial Drift
Initial Unity
Tokyo Xtreme Racer
JDM: Japanese Drift Master
Night-Runners
Wangan Midnight
Smite 2
Smite
Heroes of the Storm|HotS
Pokemon Unite
Mobile Legends: Bang Bang|MLBB
Arena of Valor
Wild Rift
Honor of Kings
Brawl Stars
Clash Royale
Clash of Clans
Boom Beach
Squad Busters
Hay Day
Monopoly GO
Subway Surfers
Temple Run
Angry Birds
Candy Crush
Geometry Dash
osu!|osu
Beat Saber
Clone Hero
Guitar Hero III
Rock Band 4
Muse Dash
A Dance of Fire and Ice|ADOFAI
Rhythm Doctor
Crypt of the NecroDancer
Hi-Fi RUSH|Hi-Fi Rush
Metal: Hellsinger
BPM: Bullets Per Minute
Friday Night Funkin'|Friday Night Funkin
StepMania
DJMAX Respect V
Taiko no Tatsujin
Project DIVA
Just Dance 2025
Synth Riders
Pistol Whip
Superhot VR
Blade & Sorcery
Boneworks
BONELAB
Pavlov VR
Contractors
Onward
Ghosts of Tabor
Into the Radius
Walkabout Mini Golf
Gorilla Tag
Population: One
VTOL VR
Phasmophobia VR
No Man's Sky VR
Elite Dangerous VR
Chess.com|Chess
Lichess
5D Chess
Shotgun King
Yu-Gi-Oh! Master Duel|Master Duel
Magic: The Gathering Arena|MTG Arena
Marvel Snap
Legends of Runeterra
Gwent
Shadowverse
Slay the Spire
Monster Train
Wildfrost
Cobalt Core
Across the Obelisk
Griftlands
Stacklands
Backpack Battles
Super Auto Pets
Mechabellum
Legion TD 2
Auto Chess
Dota Underlords
Storybook Brawl
PokerStars
Prominence Poker
Tabletop Simulator
Catan Universe
Ticket to Ride
Wingspan
Root
Gloomhaven
Codenames
Gartic Phone
Skribbl.io
Jackbox Party Pack
GeoGuessr
Wordle
Connections
Sporcle
agar.io
slither.io
diep.io
krunker.io
shellshock.io
surviv.io
tetr.io
Tetris Effect: Connected|Tetris Effect
Puyo Puyo Tetris 2
Puyo Puyo Champions
Lumines Remastered
Bejeweled 3
Zuma Deluxe
Peggle Deluxe
Peggle Nights
Baba Is You
The Witness
The Talos Principle 2
The Talos Principle
Superliminal
Antichamber
Manifold Garden
Viewfinder
Cocoon
Patrick's Parabox
Stephen's Sausage Roll
Chants of Sennaar
Lorelei and the Laser Eyes
Blue Prince
Myst
Riven
Obduction
A Short Hike
Lil Gator Game
Alba: A Wildlife Adventure
Journey
Abzu
GRIS
Neva
Spiritfarer
Coffee Talk
VA-11 Hall-A
Citizen Sleeper
Citizen Sleeper 2
Disco Elysium
Planescape: Torment
Pentiment
Norco
Kentucky Route Zero
Night in the Woods
Oxenfree
Oxenfree II
Road 96
As Dusk Falls
Slay the Princess
The Stanley Parable|Stanley Parable
The Beginner's Guide
Getting Over It
A Difficult Game About Climbing
Only Up!
Chained Together
Jump King
Pogostuck
AltF4
I Am Bread
Surgeon Simulator
Goat Simulator 3
Goat Simulator
Untitled Goose Game
Thank Goodness You're Here!
Henry Stickmin Collection
Bendy and the Ink Machine
Bendy and the Dark Revival
Hello Neighbor
Granny
Baldi's Basics
Garten of Banban
Amanda the Adventurer
Iron Lung
Inscryption
Faith: The Unholy Trinity
Fear & Hunger
Fear & Hunger 2: Termina
Darkwood
Pathologic 2
Cry of Fear
SCP: Secret Laboratory|SCP SL
SCP: Containment Breach
Backrooms: Escape Together
Escape the Backrooms
Inside the Backrooms
Devour
Demonologist
Forewarned
Ghost Watchers
Panicore
Murky Divers
Pilgrim
Kletka
Webfishing
Tiny Bookshop
Potion Craft
Potionomics
Recettear
Travellers Rest
Bear and Breakfast
Cat Cafe Manager
Sticky Business
Strange Horticulture
Good Pizza, Great Pizza
Papa's Freezeria Deluxe
Bloons Monkey City
Cookie Clicker
Melvor Idle
NGU Idle
Leaf Blower Revolution
IdleOn
Clicker Heroes
Realm Grinder
Adventure Capitalist
Universal Paperclips
A Dark Room
Kittens Game
Factorio: Space Age
Shapez 2
Mindustry
Timberborn
Kingdoms and Castles
Foundation
Ostriv
Workers & Resources: Soviet Republic
Transport Fever 2
OpenTTD
Factorio
RimWorld
Song of Syx
Norland
Going Medieval
Clanfolk
Stranded: Alien Dawn
Surviving the Aftermath
Per Aspera
Terra Nil
Endling
Stray
Little Kitty, Big City
Okami HD
Shadow of the Colossus
The Last Guardian
Ico
Gravity Rush 2
Infamous Second Son
Sly Cooper
Jak and Daxter
Crash Bandicoot 4
Crash Bandicoot N. Sane Trilogy
Spyro Reignited Trilogy
Psychonauts 2
A Hat in Time
Yooka-Laylee
Sonic Frontiers
Sonic X Shadow Generations
Sonic Mania
Sonic Adventure 2
Mega Man 11
Castlevania: Symphony of the Night
Bloodstained: Ritual of the Night
Axiom Verge
Ender Lilies
Ender Magnolia
Prince of Persia
Rayman Origins
Ghosts 'n Goblins Resurrection
Bionic Commando
Contra: Operation Galuga
Metal Slug Tactics
Metal Slug 3
Broforce
Huntdown
Hotline Miami
Ruiner
The Ascent
Synthetik
Synthetik 2
Zero Sievert
Stoneshard
Caves of Qud
Dwarf Fortress
Cataclysm: Dark Days Ahead
Tales of Maj'Eyal
Brogue
NetHack
Pixel Dungeon
Shattered Pixel Dungeon
Slay the Spire
Monster Sanctuary
Cassette Beasts
Coromon
Temtem
Nexomon
Digimon Story Cyber Sleuth
Persona 5 Tactica
Catherine: Full Body
13 Sentinels: Aegis Rim
Unicorn Overlord
Odin Sphere
Dragon's Crown
Granblue Fantasy: Relink
Granblue Fantasy Versus: Rising
Under Night In-Birth II
Melty Blood: Type Lumina
BlazBlue Centralfiction
Skullgirls
Rivals of Aether
Rivals of Aether II
Nickelodeon All-Star Brawl 2
For Honor
Absolver
Naraka: Bladepoint|Naraka Bladepoint
Eternal Return
Supervive
Battlerite
Spellbreak
Realm Royale
Hyper Scape
Vampire: The Masquerade - Bloodhunt
Darwin Project
Ring of Elysium
Super People
Scavengers
The Cycle: Frontier
Marauders
Starsiege: Deadzone
Dark and Darker
Dungeonborne
Mordhau
Chivalry: Medieval Warfare
Warhaven
Conqueror's Blade
Tiger Knight
Kingdom Under Fire
Dynasty Warriors: Origins
Dynasty Warriors 8
Samurai Warriors 5
Warriors Orochi 4
Hyrule Warriors
Dragon's Dogma 2|Dragons Dogma 2
Dragon's Dogma: Dark Arisen
Kingdoms of Amalur
Fable Anniversary
Gothic 2
Risen
ELEX
Outward
GreedFall
Vampyr
Banishers: Ghosts of New Eden
A Plague Tale: Requiem
A Plague Tale: Innocence
Hellblade: Senua's Sacrifice
Senua's Saga: Hellblade II
Kena: Bridge of Spirits
Immortals Fenyx Rising
Biomutant
Darksiders III
Darksiders II
Darksiders
Bayonetta
Astral Chain
Vanquish
Metal Gear Solid 3
Metal Gear Solid 2
Metal Gear Solid
Splinter Cell: Chaos Theory
Thief: The Dark Project
Styx: Shards of Darkness
Aragami 2
Mark of the Ninja
Invisible, Inc.
Shadow Tactics: Blades of the Shogun
Desperados III
Shadow Gambit: The Cursed Crew
Commandos: Origins
Partisans 1941
Tactical Breach Wizards
Into the Breach
Advance Wars
Wargroove 2
Valkyria Chronicles 4
Mario + Rabbids
Midnight Suns
Marvel's Guardians of the Galaxy
Marvel's Avengers
LEGO Star Wars: The Skywalker Saga
LEGO Batman
LEGO Marvel Super Heroes
LEGO Harry Potter
LEGO Fortnite
Minecraft: Story Mode
Telltale Batman
Borderlands 3
Borderlands 2
Borderlands: The Pre-Sequel
Tiny Tina's Wonderlands
Risk of Rain
Outriders
Anthem
The First Descendant
Once Human
Enshrouded
Nightingale
Soulmask
Bellwright
Aska
Myth of Empires
Last Oasis
Atlas
Conan Exiles
Icarus
Green Hell
The Infected
Subsistence
Mist Survival
Deadside
Dead Matter
SurrounDead
State of Decay
World War Z: Aftermath
Killing Floor
Zombie Army 4
Sniper Elite: Resistance
Strange Brigade
Evil West
Remnant: From the Ashes
immortals of Aveum
Forspoken
Atlas Fallen
Flintlock
Lords of the Fallen
Mortal Shell
Thymesia
Steelrising
The Surge 2
Code Vein
God Eater 3
Wild Hearts
Dauntless
Toukiden 2
Phantasy Star Online 2 New Genesis
Wayfinder
Blue Protocol
Corepunk
Ashes of Creation
Pax Dei
Dune: Awakening
Chrono Odyssey
Crimson Desert
Where Winds Meet
Phantom Blade Zero
Lost Soul Aside
Wuchang: Fallen Feathers
Tides of Annihilation
Doom: The Dark Ages
Grand Theft Auto VI|GTA VI|GTA 6
Subnautica 2
Civilization VII
Borderlands 4
Mafia: The Old Country
Ghost of Yotei
Death Stranding 2
Fable
Avowed
South of Midnight
Clair Obscur: Expedition 33|Expedition 33
Atomfall
inZOI
The Sims 4|Sims 4
The Sims 3
The Sims 2
Second Life
Roblox Studio
Blender
Unreal Engine
Unity
Godot
";

/// Partition evaluation catalog class indices into `(games, jc, sinks)`:
/// - `games`: playable video games
/// - `jc`: `"Just Chatting"`
/// - `sinks`: non-game sink classes (`Black Screen`, `Dark Loading`, `Game Launcher`, `Game Lobby`,
///   `Loading / Black`, etc.) excluded from output chapters and game pruning, but included in EM softmax.
pub fn partition_catalog_classes(class_names: &[String]) -> (Vec<usize>, Option<usize>, Vec<usize>) {
    let mut games = Vec::with_capacity(class_names.len());
    let mut jc = None;
    let mut sinks = Vec::new();
    for (idx, name) in class_names.iter().enumerate() {
        let low = name.trim().to_ascii_lowercase();
        if low == "just chatting" {
            jc = Some(idx);
        } else if matches!(
            low.as_str(),
            "black screen" | "dark loading" | "game launcher" | "game lobby" | "loading / black" | "loading" | "black" | "intro / brb" | "brb"
        ) {
            sinks.push(idx);
        } else if matches!(low.as_str(), "reacting" | "live coding") {
            // Excluded from game EM.
        } else {
            games.push(idx);
        }
    }
    (games, jc, sinks)
}

/// Non-binding filename game suggestions for the UI's "Games in VOD" input field.
pub fn suggest_games_from_paths(paths: &[String]) -> Vec<String> {
    if paths.is_empty() {
        return Vec::new();
    }
    let matcher = GameTitleMatcher::from_catalog(default_game_catalog_file(), &[]);
    let mut out = Vec::new();
    for path in paths {
        for title in matcher.filename_candidate_titles(path) {
            if !out.iter().any(|g: &String| g.eq_ignore_ascii_case(&title)) {
                out.push(title);
            }
        }
    }
    out
}

/// Normalize text to lowercase ASCII/Unicode words separated by single spaces, padded on both ends.
pub fn normalize_game_text(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 2);
    out.push(' ');
    let mut last_space = true;
    for c in raw.chars() {
        if c.is_alphanumeric() {
            for lc in c.to_lowercase() {
                out.push(lc);
            }
            last_space = false;
        } else if !last_space {
            out.push(' ');
            last_space = true;
        }
    }
    if !last_space {
        out.push(' ');
    }
    out
}

/// Default path for the externalizable game catalog (`%AppData%\Orpheus\games_catalog.json`).
pub fn games_catalog_path() -> Option<PathBuf> {
    crate::autosave::default_data_dir().map(|d| d.join("games_catalog.json"))
}

/// Build the default [`GameCatalogFile`] containing the Top-85+ visual games and 1,000+ title dictionary.
pub fn default_game_catalog_file() -> GameCatalogFile {
    let title_dictionary: Vec<String> = BUILTIN_GAME_TITLES_RAW
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(str::to_string)
        .collect();
    GameCatalogFile { version: 1, visual_games: builtin_visual_games(), title_dictionary }
}

/// Auto-write the default `games_catalog.json` to `path` if missing.
pub fn ensure_games_catalog_file(path: &Path) -> std::io::Result<()> {
    if path.is_file() {
        return Ok(());
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let catalog = default_game_catalog_file();
    let json_bytes = serde_json::to_vec_pretty(&catalog).map_err(std::io::Error::other)?;
    std::fs::write(path, json_bytes)
}

/// Parse user-entered comma-separated custom game hints (e.g. `"Arc Raiders, Bodycam, Assetto Corsa"`).
pub fn parse_custom_game_hints(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for part in raw.split([',', ';', '\n']) {
        let clean: String = part.trim().chars().take(64).collect();
        let norm = clean.to_ascii_lowercase();
        if clean.chars().count() >= 2 && seen.insert(norm) {
            out.push(clean);
            if out.len() >= MAX_CUSTOM_GAMES {
                break;
            }
        }
    }
    out
}

/// Loaded visual catalog + fast word-boundary matcher for 1,000+ game titles, HUD keywords,
/// capture filenames, and user-specified custom game hints.
#[derive(Clone, Debug)]
pub struct GameTitleMatcher {
    pub visual_games: Vec<GameCatalogEntry>,
    /// `(padded_needle, canonical_title, is_custom)` sorted longest-first for greedy exact matching.
    title_patterns: Vec<(String, String, bool)>,
    /// `(lowercase_keyword, canonical_title)` for HUD OCR & transcript keyword cues.
    hud_patterns: Vec<(String, String)>,
    pub dictionary_title_count: usize,
}

impl GameTitleMatcher {
    /// Build a matcher from a [`GameCatalogFile`] plus optional high-priority user `custom_games`.
    pub fn from_catalog(mut catalog: GameCatalogFile, custom_games: &[String]) -> Self {
        // Merge any newly added built-in visual games or aliases (e.g. "The Binding of Isaac",
        // Bulgarian stream title aliases) into older on-disk `games_catalog.json` files.
        let builtins = builtin_visual_games();
        let mut by_lower: HashMap<String, usize> =
            catalog.visual_games.iter().enumerate().map(|(i, g)| (g.title.to_ascii_lowercase(), i)).collect();
        for b in builtins {
            let key = b.title.to_ascii_lowercase();
            if let Some(&idx) = by_lower.get(&key) {
                let existing = &mut catalog.visual_games[idx];
                if existing.title.eq_ignore_ascii_case("Just Chatting") {
                    // Strictly use the clean full-screen non-gameplay prompts for Just Chatting.
                    existing.prompts = b.prompts;
                } else {
                    for prompt in b.prompts {
                        if !existing.prompts.iter().any(|p| p.eq_ignore_ascii_case(&prompt)) {
                            existing.prompts.push(prompt);
                        }
                    }
                }
                for alias in b.aliases {
                    if !existing.aliases.iter().any(|a| a.eq_ignore_ascii_case(&alias)) {
                        existing.aliases.push(alias);
                    }
                }
            } else {
                by_lower.insert(key, catalog.visual_games.len());
                catalog.visual_games.push(b);
            }
        }

        let mut seen_visual: HashSet<String> = catalog.visual_games.iter().map(|g| g.title.to_ascii_lowercase()).collect();
        let mut custom_entries = Vec::new();
        for cg in custom_games.iter().take(MAX_CUSTOM_GAMES) {
            let trimmed = cg.trim();
            if trimmed.is_empty() {
                continue;
            }
            if seen_visual.insert(trimmed.to_ascii_lowercase()) {
                custom_entries.push(GameCatalogEntry {
                    title: trimmed.to_string(),
                    prompts: vec![
                        format!("{trimmed} PC gameplay HUD screenshot"),
                        format!("playing {trimmed} video game"),
                    ],
                    hud_keywords: vec![trimmed.to_ascii_lowercase()],
                    aliases: vec![trimmed.to_string()],
                });
            }
        }
        // Put user custom games at the front so they are checked with highest priority.
        if !custom_entries.is_empty() {
            custom_entries.extend(catalog.visual_games);
            catalog.visual_games = custom_entries;
        }

        let mut needle_map: HashMap<String, (String, bool)> = HashMap::new();
        let mut register_needle = |raw_alias: &str, canonical: &str, is_custom: bool, allow_short: bool| {
            let norm = normalize_game_text(raw_alias);
            let inner_len = norm.trim().chars().count();
            if inner_len < 2 || (!allow_short && inner_len < 4) {
                return;
            }
            // Reject ambiguous pure-numeric or ultra-common English words as standalone OCR titles.
            if matches!(
                norm.trim(),
                "rust" | "control" | "inside" | "limbo" | "prey" | "raft" | "scum" | "stray" | "root" | "myst" | "hades" | "blush" | "blur" | "grid" | "home" | "play" | "game" | "live" | "menu" | "exit" | "quit" | "save" | "load" | "open" | "next" | "back" | "start" | "ready" | "unity" | "steam" | "blend"
            ) && !is_custom
                && !allow_short
            {
                return;
            }
            needle_map.entry(norm).or_insert_with(|| (canonical.to_string(), is_custom));
        };

        // 1. Register user custom games with highest priority.
        for cg in custom_games {
            register_needle(cg, cg.trim(), true, true);
        }

        // 2. Register visual catalog titles & aliases.
        for g in &catalog.visual_games {
            if matches!(
                g.title.as_str(),
                "Just Chatting" | "Reacting" | "Live Coding" | "Black Screen" | "Dark Loading" | "Game Launcher" | "Game Lobby"
            ) {
                continue;
            }
            register_needle(&g.title, &g.title, false, true);
            for alias in &g.aliases {
                register_needle(alias, &g.title, false, true);
            }
        }

        // 3. Register 1,000+ Steam/Twitch dictionary titles & aliases.
        let mut dict_count = 0usize;
        for line in &catalog.title_dictionary {
            let mut parts = line.split('|').map(str::trim).filter(|s| !s.is_empty());
            let Some(canonical) = parts.next() else { continue };
            dict_count += 1;
            register_needle(canonical, canonical, false, false);
            for alias in parts {
                let short_ok = alias.len() >= 3;
                register_needle(alias, canonical, false, short_ok);
            }
        }

        let mut title_patterns: Vec<(String, String, bool)> =
            needle_map.into_iter().map(|(needle, (title, is_custom))| (needle, title, is_custom)).collect();
        // Sort custom first, then longest needle first so "Counter-Strike 2" beats "Counter-Strike".
        title_patterns.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| b.0.len().cmp(&a.0.len())).then_with(|| a.0.cmp(&b.0)));

        let mut hud_patterns = Vec::new();
        for g in &catalog.visual_games {
            for kw in &g.hud_keywords {
                let low = kw.trim().to_ascii_lowercase();
                if low.len() >= 3 {
                    hud_patterns.push((low, g.title.clone()));
                }
            }
        }

        Self { visual_games: catalog.visual_games, title_patterns, hud_patterns, dictionary_title_count: dict_count }
    }

    /// Load the catalog from `%AppData%\Orpheus\games_catalog.json` (auto-creating it if missing)
    /// and combine with any user-entered `custom_games`.
    pub fn load_default(custom_games: &[String]) -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        let catalog = if let Some(path) = games_catalog_path() {
            let _ = ensure_games_catalog_file(&path);
            load_catalog_from_path(&path).unwrap_or_else(default_game_catalog_file)
        } else {
            default_game_catalog_file()
        };
        #[cfg(target_arch = "wasm32")]
        let catalog = default_game_catalog_file();

        Self::from_catalog(catalog, custom_games)
    }

    /// Extract pure candidate game titles referenced in a clip's filename (zero numeric bias).
    /// Used strictly to ensure candidate titles exist in the CLIP evaluation catalog
    /// (e.g. `"ЛИГИ"` -> `"League of Legends"`, `"РП"` / `"RP"` -> `"Minecraft"` + `"GTA V"`,
    /// `"АЙЗАК"` -> `"The Binding of Isaac"`).
    pub fn filename_candidate_titles(&self, path: &str) -> Vec<String> {
        self.match_all_filename_games(path).into_iter().map(|(title, _)| title).collect()
    }

    /// Match all distinct games mentioned in a clip's source filename.
    ///
    /// - Single-game capture filenames (e.g. `GTA V_2026.01.01.mp4`, `19.08.2024_2 ЛИГИ.mp4`)
    ///   return 1 entry with the full boost (`+0.14` / `+0.18`).
    /// - Multi-game stream VOD filenames (e.g. `19.08.2024_2 ЛИГИ И МАЙНКРАФТ.mp4`) return all
    ///   matched games with a balanced prior boost (`+0.045`) so CLIP can still distinguish each
    ///   segment cleanly instead of locking the entire VOD to the first matched title.
    pub fn match_all_filename_games(&self, path: &str) -> Vec<(String, f32)> {
        let fname = Path::new(path).file_name().and_then(|s| s.to_str()).unwrap_or(path);
        let stem = Path::new(fname).file_stem().and_then(|s| s.to_str()).unwrap_or(fname);
        let stripped = strip_capture_suffixes(stem);
        let padded = normalize_game_text(&stripped);
        let full_padded = normalize_game_text(stem);

        let mut matches: Vec<(String, f32)> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        for (needle, title, is_custom) in &self.title_patterns {
            if padded.contains(needle.as_str()) || full_padded.contains(needle.as_str()) {
                let key = title.to_ascii_lowercase();
                if seen.insert(key) {
                    let boost = if *is_custom { 0.18 } else { 0.14 };
                    matches.push((title.clone(), boost));
                }
            }
        }
        // Standalone "РП" / "RP" stream keyword -> mild candidate prior (+0.025) for Minecraft and
        // GTA V so both enter the Pass-1 candidate pool without ever locking the file to one game.
        let has_rp_keyword = padded.contains(" рп ")
            || full_padded.contains(" рп ")
            || padded.contains(" rp ")
            || full_padded.contains(" rp ");
        if has_rp_keyword {
            for rp_game in ["Minecraft", "GTA V"] {
                if seen.insert(rp_game.to_ascii_lowercase()) {
                    matches.push((rp_game.to_string(), 0.025));
                }
            }
        }
        if matches.len() >= 2 {
            for (_, boost) in &mut matches {
                *boost = boost.min(0.045);
            }
            return matches;
        }
        if !matches.is_empty() {
            return matches;
        }
        if let Some(single) = self.match_filename(path) {
            return vec![single];
        }
        Vec::new()
    }

    /// Match a clip's source filename against custom hints, the 1,000+ game title dictionary,
    /// or a clean stripped ShadowPlay/OBS game capture title.
    pub fn match_filename(&self, path: &str) -> Option<(String, f32)> {
        let fname = Path::new(path).file_name().and_then(|s| s.to_str()).unwrap_or(path);
        let stem = Path::new(fname).file_stem().and_then(|s| s.to_str()).unwrap_or(fname);
        let stripped = strip_capture_suffixes(stem);
        let padded = normalize_game_text(&stripped);
        let full_padded = normalize_game_text(stem);

        for (needle, title, is_custom) in &self.title_patterns {
            if padded.contains(needle.as_str()) || full_padded.contains(needle.as_str()) {
                let boost = if *is_custom { 0.18 } else { 0.14 };
                return Some((title.clone(), boost));
            }
        }

        // Check ambiguous short game names (like "Rust", "Control", "Stray") specifically on stripped filenames
        // where a ShadowPlay capture is literally named `Rust_2026.12.02.mp4` or `Rust 2026.12.02.mp4`.
        let trimmed = padded.trim();
        for &(short_key, canonical) in &[
            ("rust", "Rust"),
            ("control", "Control"),
            ("inside", "Inside"),
            ("limbo", "Limbo"),
            ("prey", "Prey"),
            ("raft", "Raft"),
            ("scum", "SCUM"),
            ("stray", "Stray"),
            ("hades", "Hades"),
            ("repo", "R.E.P.O."),
            ("r e p o", "R.E.P.O."),
        ] {
            if trimmed == short_key {
                return Some((canonical.to_string(), 0.14));
            }
        }

        // If the filename clearly had a ShadowPlay/OBS capture timestamp stripped and the remaining
        // prefix is a non-generic game title (e.g. `My Indie Game_2026.12.02-15.30.mp4`), extract it!
        if stripped.len() + 4 <= stem.len()
            && let Some(clean) = extract_clean_game_name_from_prefix(&stripped)
        {
            return Some((clean, 0.12));
        }
        None
    }

    /// Match Windows WinRT OCR text or Whisper transcript text against HUD keywords,
    /// custom user game hints, and the 1,000+ game title dictionary (word-boundary safe, len >= 4).
    pub fn match_ocr_or_transcript(&self, text: &str) -> Option<(String, f32)> {
        let lower = text.to_ascii_lowercase();
        if lower.trim().len() < 3 {
            return None;
        }
        for (kw, title) in &self.hud_patterns {
            if lower.contains(kw.as_str()) {
                return Some((title.clone(), 0.09));
            }
        }
        let padded = normalize_game_text(text);
        for (needle, title, is_custom) in &self.title_patterns {
            let inner = needle.trim();
            if inner.chars().count() < 4 && !*is_custom {
                continue;
            }
            if padded.contains(needle.as_str()) {
                let boost = if *is_custom { 0.14 } else { 0.09 };
                return Some((title.clone(), boost));
            }
        }
        None
    }
}

/// Load a [`GameCatalogFile`] from disk safely (bounded size, merges built-in entries if missing).
pub fn load_catalog_from_path(path: &Path) -> Option<GameCatalogFile> {
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() || meta.len() == 0 || meta.len() > MAX_CATALOG_BYTES {
        return None;
    }
    let raw = std::fs::read_to_string(path).ok()?;
    let parsed: GameCatalogFile = serde_json::from_str(&raw).ok()?;
    if parsed.visual_games.is_empty() && parsed.title_dictionary.is_empty() {
        return None;
    }
    Some(parsed)
}

/// Strip leading stream recording date/part prefixes such as `19.08.2024_2 `, `2024-08-19 `,
/// `2024.08.19_1 - `, or `19-08-2024 ` while leaving normal titles untouched.
pub fn strip_leading_date_prefix(input: &str) -> &str {
    let s = input.trim_start();
    let bytes = s.as_bytes();
    if bytes.len() < 10 {
        return s;
    }
    let is_sep = |b: u8| matches!(b, b'.' | b'-' | b'_' | b'/');
    let dmy = bytes[0].is_ascii_digit()
        && bytes[1].is_ascii_digit()
        && is_sep(bytes[2])
        && bytes[3].is_ascii_digit()
        && bytes[4].is_ascii_digit()
        && is_sep(bytes[5])
        && bytes[6..10].iter().all(u8::is_ascii_digit);
    let ymd = bytes[0..4].iter().all(u8::is_ascii_digit)
        && is_sep(bytes[4])
        && bytes[5].is_ascii_digit()
        && bytes[6].is_ascii_digit()
        && is_sep(bytes[7])
        && bytes[8].is_ascii_digit()
        && bytes[9].is_ascii_digit();
    if !dmy && !ymd {
        return s;
    }
    let mut rest = &s[10..];
    // Optional stream part suffix like `_2`, `-01`, `_part2` immediately following the date.
    if let Some(after_sep) = rest.strip_prefix('_').or_else(|| rest.strip_prefix('-')) {
        let digits = after_sep.bytes().take_while(u8::is_ascii_digit).count();
        if digits > 0 && digits <= 3 {
            let after_digits = &after_sep[digits..];
            if after_digits.is_empty()
                || after_digits.starts_with([' ', '_', '-', '.'])
            {
                rest = after_digits;
            }
        }
    }
    rest.trim_start_matches([' ', '_', '-', '.'])
}

/// Strip ShadowPlay / Radeon ReLive / OBS timestamps and capture suffixes from a file stem:
/// e.g. `"Rust_2026.12.02-15.30.mp4"` -> `"Rust"`,
/// `"19.08.2024_2 ЛИГИ И МАЙНКРАФТ"` -> `"ЛИГИ И МАЙНКРАФТ"`,
/// `"Counter-Strike 2_replay_2024.06.13-22.06"` -> `"Counter-Strike 2"`,
/// `"League of Legends (TM) Client 2025.11.05 - 23.25"` -> `"League of Legends"`.
pub fn strip_capture_suffixes(stem: &str) -> String {
    let mut s = strip_leading_date_prefix(stem.trim()).to_string();
    let lower = s.to_ascii_lowercase();
    for marker in ["_replay", " replay", " (tm) client", " (tm)", " - 20", "_20", " 20", "_19", " 19"] {
        if let Some(idx) = lower.find(marker)
            && idx > 0
            && s.is_char_boundary(idx)
        {
            s.truncate(idx);
            break;
        }
    }
    s.trim_matches(|c: char| matches!(c, ' ' | '_' | '-' | '.')).to_string()
}

fn extract_clean_game_name_from_prefix(prefix: &str) -> Option<String> {
    let cleaned = prefix.replace('_', " ");
    let trimmed = cleaned.trim();
    if trimmed.chars().count() < 3 || trimmed.chars().count() > 48 {
        return None;
    }
    if !trimmed.chars().any(char::is_alphabetic) {
        return None;
    }
    let low = trimmed.to_ascii_lowercase();
    const GENERIC: &[&str] = &[
        "replay",
        "obs",
        "recording",
        "record",
        "video",
        "clip",
        "capture",
        "desktop",
        "screen",
        "untitled",
        "movie",
        "stream",
        "vod",
        "highlight",
        "radeon",
        "relive",
        "shadowplay",
        "geforce",
        "nvidia",
        "amd",
        "gameplay",
        "test",
        "demo",
        "sample",
        "clip1",
        "clip2",
    ];
    if GENERIC.iter().any(|g| low == *g || low.starts_with(&format!("{g} "))) {
        return None;
    }
    Some(trimmed.to_string())
}

/// Maximum number of rolling L2-normalized CLIP visual prototypes stored per game.
pub const MAX_VISUAL_PROTOTYPES_PER_GAME: usize = 5;
const MAX_VISUAL_PROTOTYPES_BYTES: u64 = 16 * 1024 * 1024;
const MAX_PROTOTYPE_DIM: usize = 4096;

/// Persistent streamer-confirmed per-game CLIP visual prototype embeddings
/// stored at `%AppData%\Orpheus\vod_visual_prototypes.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VisualPrototypeStore {
    #[serde(default = "default_proto_store_version")]
    pub version: u32,
    #[serde(default)]
    pub prototypes: HashMap<String, Vec<Vec<f32>>>,
}

fn default_proto_store_version() -> u32 {
    1
}

impl Default for VisualPrototypeStore {
    fn default() -> Self {
        Self { version: 1, prototypes: HashMap::new() }
    }
}

fn l2_normalize_embedding(v: &[f32]) -> Option<Vec<f32>> {
    if v.is_empty() || v.len() > MAX_PROTOTYPE_DIM || !v.iter().all(|x| x.is_finite()) {
        return None;
    }
    let norm = v.iter().map(|x| f64::from(*x) * f64::from(*x)).sum::<f64>().sqrt();
    if !norm.is_finite() || norm <= 1e-8 {
        return None;
    }
    let inv = (1.0 / norm) as f32;
    Some(v.iter().map(|x| x * inv).collect())
}

impl VisualPrototypeStore {
    /// Add a confirmed L2-normalized CLIP embedding for `game` (rolling cap of 5 per game).
    /// Returns the total prototype count stored for `game`, or `None` if input is invalid.
    pub fn add_prototype(&mut self, game: &str, embedding: &[f32]) -> Option<usize> {
        let trimmed = game.trim();
        if trimmed.is_empty() || trimmed.len() > 120 {
            return None;
        }
        let norm_emb = l2_normalize_embedding(embedding)?;
        let existing_key = self
            .prototypes
            .keys()
            .find(|k| k.eq_ignore_ascii_case(trimmed))
            .cloned()
            .unwrap_or_else(|| trimmed.to_string());
        let entry = self.prototypes.entry(existing_key).or_default();
        entry.push(norm_emb);
        if entry.len() > MAX_VISUAL_PROTOTYPES_PER_GAME {
            let excess = entry.len() - MAX_VISUAL_PROTOTYPES_PER_GAME;
            entry.drain(0..excess);
        }
        Some(entry.len())
    }

    /// Look up saved L2-normalized visual prototypes for `game` (case-insensitive).
    pub fn prototypes_for(&self, game: &str) -> &[Vec<f32>] {
        let trimmed = game.trim();
        if let Some(v) = self.prototypes.get(trimmed) {
            return v.as_slice();
        }
        for (k, v) in &self.prototypes {
            if k.eq_ignore_ascii_case(trimmed) {
                return v.as_slice();
            }
        }
        &[]
    }

    /// True if no visual prototypes have been saved yet.
    pub fn is_empty(&self) -> bool {
        self.prototypes.values().all(Vec::is_empty)
    }
}

/// Default path for persistent streamer visual prototypes (`%AppData%\Orpheus\vod_visual_prototypes.json`).
pub fn visual_prototypes_path() -> Option<PathBuf> {
    crate::autosave::default_data_dir().map(|d| d.join("vod_visual_prototypes.json"))
}

/// Load [`VisualPrototypeStore`] from `path` safely (bounded size, validates finite normalized vectors).
pub fn load_visual_prototypes_from_path(path: &Path) -> VisualPrototypeStore {
    let Ok(meta) = std::fs::metadata(path) else {
        return VisualPrototypeStore::default();
    };
    if !meta.is_file() || meta.len() == 0 || meta.len() > MAX_VISUAL_PROTOTYPES_BYTES {
        return VisualPrototypeStore::default();
    }
    let Ok(raw) = std::fs::read_to_string(path) else {
        return VisualPrototypeStore::default();
    };
    let Ok(parsed) = serde_json::from_str::<VisualPrototypeStore>(&raw) else {
        return VisualPrototypeStore::default();
    };
    let mut clean = VisualPrototypeStore::default();
    for (game, vecs) in parsed.prototypes {
        for emb in vecs {
            let _ = clean.add_prototype(&game, &emb);
        }
    }
    clean
}

/// Load [`VisualPrototypeStore`] from the default `%AppData%\Orpheus\vod_visual_prototypes.json`.
pub fn load_visual_prototypes() -> VisualPrototypeStore {
    visual_prototypes_path()
        .map(|p| load_visual_prototypes_from_path(&p))
        .unwrap_or_default()
}

/// Save [`VisualPrototypeStore`] to `path`.
pub fn save_visual_prototypes_to_path(path: &Path, store: &VisualPrototypeStore) -> std::result::Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("failed to create visual prototypes dir: {e}"))?;
    }
    let body = serde_json::to_string_pretty(store).map_err(|e| format!("failed to serialize visual prototypes: {e}"))?;
    std::fs::write(path, body).map_err(|e| format!("failed to write visual prototypes: {e}"))
}

/// Append a confirmed visual prototype for `game` to `%AppData%\Orpheus\vod_visual_prototypes.json`.
pub fn record_visual_prototype(game: &str, embedding: &[f32]) -> std::result::Result<usize, String> {
    let path = visual_prototypes_path().ok_or_else(|| "Unable to resolve application data directory".to_string())?;
    let mut store = load_visual_prototypes_from_path(&path);
    let count = store
        .add_prototype(game, embedding)
        .ok_or_else(|| format!("Invalid game title or CLIP embedding for '{game}'"))?;
    save_visual_prototypes_to_path(&path, &store)?;
    Ok(count)
}
