"""The program Streamlit runs: the top of the site, and the page chosen in it.

Streamlit runs this file from top to bottom at every click. The pages are
functions of :mod:`seriea.web.pages`, so there is little to see here.
"""

from pathlib import Path

import streamlit as st

from seriea.web import badges, pages

HERE = Path(__file__).parent

st.set_page_config(page_icon=str(HERE / "static" / "icon.svg"), layout="wide")
st.html(HERE / "style.css")
st.html(f"<style>{badges.stylesheet()}</style>")

menu = {
    "next-round": st.Page(pages.next_round, title="Next round", default=True),
    "season": st.Page(pages.season, title="Season", url_path="season"),
    "teams": st.Page(pages.teams, title="Teams", url_path="teams"),
    "method": st.Page(pages.about, title="How it works", url_path="method"),
}
current = st.navigation(list(menu.values()), position="hidden")

with st.container(key="masthead", horizontal=True, vertical_alignment="center"):
    st.html('<p class="brand">Serie A Predictor</p>', width="content")
    for name, page in menu.items():
        with st.container(key=f"menu-{name}{'-open' if page is current else ''}", width="content"):
            st.page_link(page)

current.run()
