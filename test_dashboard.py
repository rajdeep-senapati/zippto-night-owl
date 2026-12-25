from streamlit.testing.v1 import AppTest


def test_dashboard():
    app = AppTest.from_file("app.py", default_timeout=90).run()
    assert not app.exception
    for index in [0, 1, 2, 3]:
        field = app.multiselect[index]
        field.set_value(field.value[:1]).run()
        assert not app.exception
    for page in app.radio[0].options:
        app.radio[0].set_value(page).run()
        assert not app.exception, page
        if page == "Data & Qs":
            for view in app.radio[1].options:
                app.radio[1].set_value(view).run()
                assert not app.exception, view
    print("Dashboard smoke tests passed")


if __name__ == "__main__":
    test_dashboard()
