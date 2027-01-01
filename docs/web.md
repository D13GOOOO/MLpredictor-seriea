# The web app

`seriea web` starts the app and opens it in the browser, at
<http://127.0.0.1:8501> (`--port` changes the last number). `Ctrl+C` in the
terminal stops it.

It needs the data on this computer: `seriea update` downloads them, and the
fixture list needs a free key ([fixtures.md](fixtures.md)). If something is
missing, the page says what to run.

## The pages

- **Next round.** The matches day by day, with the chances of a home win, a
  draw and an away win. Pressing one shows its details beside the list: the
  goals expected, the chance of every score and, once they are known, the
  bookmakers' chances and the missing regulars.
- **Season.** The title, top four, top six and relegation chances from ten
  thousand simulated seasons ([simulation.md](simulation.md)), how often each
  team ends in each place, and the points today and at the end.
- **Teams.** Attack and defence of each team as the model sees them today, and
  the history of the [Elo ratings](ratings.md), up to four teams at a time.
- **How it works.** The method, how far to trust it, and all the sources.

## Things worth knowing

**The first opening takes a while: about 40 seconds.** The model walks through
thirty years of matches, just as in the backtest. It happens twice, once for
the next round and once for the season and the teams, and it takes longer if
the pages are opened together. The results are then kept in memory until the
data change: a `seriea update`, a match that starts or, for the season and the
strengths, a new day. Nothing is kept on disk.

**It shows what the commands print.** The forecasts are those of `seriea
predict` and the season is that of `seriea simulate`, since the code is the
same. One difference: the squads announced an hour before kick-off are read
only by `seriea predict --squads`, because each reading uses up some of the
day's requests.

**The scores and the three chances may differ slightly.** The scores come from
the goals model. The chances of home win, draw and away win are corrected
afterwards, for the draws and the missing regulars
([ensembles.md](ensembles.md)), and those corrections say nothing about the
single scores. So adding up the cells of a match may give, say, 28% of draws
where the forecast says 30%.

**It only reads.** It downloads nothing and writes nothing. The record of the
forecasts belongs to `seriea predict`, which writes them down before the
matches.

**It keeps no score of this season.** The matches from January 2027 are sealed
until the final check ([final-check.md](final-check.md)). A page with the right
and wrong forecasts would be an invitation to look, and then to change the
model.

## The design

- **The emblems.** Each club has one, drawn for this project
  (`seriea.web.badges`) like a coat of arms: a shield in the club's colours and
  an old symbol of the club or of its city, such as the wolf of Rome, the lily
  of Florence, the griffin of Genoa or the ladder of Verona's lords. They are
  not the official crests, which are registered trademarks, and are not traced
  from them. The figures are by Lorc, Delapouite, Zajkonur and Skoll, from
  [game-icons.net](https://game-icons.net/), under
  [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/), recoloured. A newly
  promoted club needs a line there, and a test says so.
- **Colour belongs to the data.** Blue is always the home side, grey the draw
  and amber the away side, in the list, in the bars and in the scores. There is
  always a number too, for those who cannot tell the colours apart.
- **One typeface**, [Archivo](https://github.com/Omnibus-Type/Archivo) by
  Omnibus-Type, wide in the titles and with figures that line up in the tables.
  It is free (SIL Open Font License) and its file is in the project, so that
  opening the app contacts no other site.
- **Everything is drawn in the page**, not as pictures, so it stays sharp at any
  size. It adapts to narrow windows and can be used from the keyboard.

`style.css` relies on two names internal to Streamlit, to hide its header and
to set the width of the page. The version of Streamlit is fixed in the
lockfile: look at the pages after upgrading it.

## Security

Streamlit is made for sharing pages, and its usual settings reflect that.
`seriea web` changes them whatever the user's own configuration says
(`seriea.web.server`):

| Setting | Why |
|---|---|
| `server.address=127.0.0.1` | By default anyone on the same network could open the app |
| `browser.gatherUsageStats=false` | No statistics to Streamlit's makers |
| `server.showEmailPrompt=false` | No request for an email address |
| `logger.hideWelcomeMessage=true` | Hides the welcome and, with it, a button that installs files for coding assistants in the user's folder |
| `client.toolbarMode=minimal` | No button to publish the app online |

The app never shows the keys. Do not put it on the internet as it is: it has no
password, and the line-ups come from a source that does not allow passing its
data on ([players.md](players.md)).

## The code

The modules of `seriea.web`:

- `server` starts the app;
- `app` is the top of the site and its menu;
- `pages` has a function for each page;
- `blocks` draws the pieces they are made of, as HTML: the fixture list, the
  tables, the map of the teams;
- `badges` draws the emblems of the clubs;
- `data` computes the slow results and keeps them.

`tests/test_web_design.py` checks that the pieces show the right numbers, that
every club has its emblem and that names cannot become code. `tests/test_web.py` opens every page without a browser, on a made-up league. It
checks that each page names author and sources, that opening one writes no
forecast, that missing data give an explanation and not an error, and that the
server only listens to this computer.
