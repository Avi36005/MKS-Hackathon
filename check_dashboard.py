"""Exercise dashboard views and controls without opening a network port."""
from pathlib import Path
import unittest
from streamlit.testing.v1 import AppTest


class DashboardChecks(unittest.TestCase):
    def test_views_and_filters(self):
        app = AppTest.from_file(str(Path(__file__).with_name('app.py')), default_timeout=45).run()
        self.assertFalse(list(app.exception))
        views = app.sidebar.radio[0].options
        for view in views:
            with self.subTest(view=view):
                app.sidebar.radio[0].set_value(view).run()
                self.assertFalse(list(app.exception))
        app.sidebar.radio[0].set_value('Forecast & accuracy').run()
        app.sidebar.multiselect[1].set_value(['BSS-001']).run()
        app.sidebar.multiselect[2].set_value(['North America']).run()
        self.assertFalse(list(app.exception))
        self.assertNotEqual(app.metric[0].value, '—')
        self.assertEqual(len(app.get('plotly_chart')), 1)
        for dim in ['Region','Horizon']:
            next(widget for widget in app.radio if widget.label=='Breakdown').set_value(dim).run()
            self.assertFalse(list(app.exception))
        # A planned launch has no training history. All filters/views should still work.
        app.sidebar.multiselect[1].set_value(['PTC-029']).run()
        for view in views:
            with self.subTest(cold_start_view=view):
                app.sidebar.radio[0].set_value(view).run()
                self.assertFalse(list(app.exception))


if __name__ == '__main__':
    unittest.main(verbosity=2)
