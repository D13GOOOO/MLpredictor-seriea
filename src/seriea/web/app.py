"""The program Streamlit runs: the menu, and the page chosen in it.

Streamlit runs this file from top to bottom at every click. The pages are
functions of :mod:`seriea.web.pages`, so there is little to see here.
"""

import streamlit as st

from seriea.web import pages

st.set_page_config(page_title="Serie A Predictor", page_icon="⚽", layout="centered")
st.navigation(
    [
        st.Page(pages.next_round, title="Next round", icon="📅", default=True),
        st.Page(pages.season, title="Season", icon="🏆", url_path="season"),
        st.Page(pages.teams, title="Teams", icon="📈", url_path="teams"),
        st.Page(pages.about, title="How it works", icon="📖", url_path="about"),
    ]
).run()
