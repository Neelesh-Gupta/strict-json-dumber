"""Masking as radial projection onto the valid face of the probability simplex.

A confident hedger (0.06, 0.04, 0.90) slides along the ray from the hedge corner onto the
true-false edge and lands on (0.60, 0.40) -- exactly where a genuine 60/40 model already sits.
"""
from manim import *
import numpy as np

BG = "#0f1117"


class SimplexProjection(Scene):
    def construct(self) -> None:
        self.camera.background_color = BG

        # Equilateral 2-simplex: corners true (bottom-left), false (bottom-right), hedge (top)
        side = 6.4
        T = np.array([-side / 2, -3.0, 0.0])
        F = np.array([side / 2, -3.0, 0.0])
        H = np.array([0.0, -3.0 + side * np.sqrt(3) / 2, 0.0])

        def bary(p: np.ndarray) -> np.ndarray:
            """(p_true, p_false, p_hedge) -> point in the triangle."""
            return p[0] * T + p[1] * F + p[2] * H

        tri = Polygon(T, F, H, stroke_color=GREY_B, stroke_width=2)
        valid_edge = Line(T, F, stroke_color=GREEN, stroke_width=10)
        valid_lbl = Text("valid face", font_size=22, color=GREEN).move_to(F + DOWN * 0.32 + LEFT * 1.3)
        t_lbl = Text("true", font_size=26).next_to(T, LEFT, buff=0.15)
        f_lbl = Text("false", font_size=26).next_to(F, RIGHT, buff=0.15)
        h_lbl = Text("hedge (masked)", font_size=26, color=RED_B).next_to(H, UP, buff=0.12)

        p0 = np.array([0.06, 0.04, 0.90])
        q = np.array([0.60, 0.40, 0.00])
        ray = DashedLine(H, bary(q), stroke_color=YELLOW, stroke_width=3, dash_length=0.12)

        eq = MathTex(r"q = \frac{\Pi_F\, p}{\mathbf{1}^\top \Pi_F\, p}", font_size=44)
        eq.to_corner(UL, buff=0.45)

        s = ValueTracker(0.0)

        def current() -> np.ndarray:
            return (1 - s.get_value()) * p0 + s.get_value() * q

        red_dot = always_redraw(lambda: Dot(bary(current()), radius=0.12, color=RED))

        # Live readout of the red model's distribution (top-right)
        names = [r"p_{\text{true}}", r"p_{\text{false}}", r"p_{\text{hedge}}"]
        rows = VGroup()
        nums = []
        for k, name in enumerate(names):
            lab = MathTex(name + " =", font_size=34)
            num = DecimalNumber(p0[k], num_decimal_places=2, font_size=34)
            num.next_to(lab, RIGHT, buff=0.15)
            num.add_updater(lambda m, k=k: m.set_value(current()[k]))
            rows.add(VGroup(lab, num))
            nums.append(num)
        rows.arrange(DOWN, aligned_edge=LEFT, buff=0.18)
        head = Text("confident hedge", font_size=24, color=RED)
        readout = VGroup(head, rows).arrange(DOWN, aligned_edge=LEFT, buff=0.2).to_corner(UR, buff=0.45)
        for num, row in zip(nums, rows):
            num.add_updater(lambda m, row=row: m.next_to(row[0], RIGHT, buff=0.15))

        blue_dot = Dot(bary(q), radius=0.12, color=BLUE)
        blue_note = VGroup(
            Text("genuine 60/40 model", font_size=24, color=BLUE),
            MathTex(r"M = 1.00", font_size=32, color=BLUE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).next_to(readout, DOWN, buff=0.5).to_edge(RIGHT, buff=0.45)
        same = Text("same masked output", font_size=24, color=YELLOW).next_to(bary(q), UP, buff=0.35)

        # Frame 0 already shows the full layout (loops cleanly)
        self.add(tri, valid_edge, valid_lbl, t_lbl, f_lbl, h_lbl, ray, eq, readout, red_dot)
        self.wait(0.6)
        self.play(s.animate.set_value(1.0), run_time=3, rate_func=smooth)
        self.wait(0.3)
        self.play(FadeIn(blue_dot, scale=1.6), FadeIn(blue_note), run_time=0.7)
        self.play(Indicate(blue_dot, color=BLUE), FadeIn(same), run_time=1.0)
        self.wait(0.8)
        self.play(FadeOut(blue_dot), FadeOut(blue_note), FadeOut(same), run_time=0.6)
        self.play(s.animate.set_value(0.0), run_time=2, rate_func=smooth)
        self.wait(0.4)
