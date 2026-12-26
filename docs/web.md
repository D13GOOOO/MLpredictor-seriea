# The web app

`seriea web` starts the app and opens it in the browser, at
<http://127.0.0.1:8501> (`--port` changes the last number). `Ctrl+C` in the
terminal stops it.

It needs the data on this computer: `seriea update` downloads them, and the
fixture list needs a free key ([fixtures.md](fixtures.md)). If something is
missing, the page says what to run.

## The pages

- **Next round.** The chances of a home win, a draw and an away win for each
  match, in a chart and in a table; the bookmakers' ones too, once their odds
  are out. Below, one match at a time, the chance of every score.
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
until the final check ([evaluation.md](evaluation.md)). A page with the right
and wrong forecasts would be an invitation to look, and then to change the
model.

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

Four small modules in `seriea.web`: `server` starts the app, `app` is the menu,
`pages` has a function for each page and `data` computes the slow results and
keeps them. Charts and tables come from the package (`seriea.charts`,
`seriea.tables`), like those of the notebooks and of the command line.

`tests/test_web.py` opens every page without a browser, on a made-up league. It
checks that each page names author and sources, that opening one writes no
forecast, that missing data give an explanation and not an error, and that the
server only listens to this computer.
