from streamlit.testing.v1 import AppTest

from ui.prediction import EXAMPLES


def open_page(name):
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    return app.sidebar.radio[0].set_value(name).run()


def test_every_page_opens():
    for page in ("🏠 Accueil", "🔮 Prédiction", "ℹ️ À propos"):
        assert not open_page(page).exception


def test_each_example_gets_its_own_result():
    results = []
    for example in EXAMPLES:
        app = open_page("🔮 Prédiction")
        app.main.radio[0].set_value(example).run()
        app.button[0].click().run()
        assert not app.exception
        results.append(next(m.value for m in app.markdown if 'class="result ' in m.value))
    assert "Risque faible" in results[0]
    assert "incertain" in results[1]
    assert "Risque élevé" in results[2]
