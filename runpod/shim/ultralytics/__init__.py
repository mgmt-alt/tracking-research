"""Stand-in for the four ultralytics helpers tracklab's tracker plugins import.

tracklab lists ultralytics (AGPL-3.0) as a dependency, but the code sn-gamestate
runs only needs box conversions, a logger and two version checks from it. This
package provides those, written here, so ultralytics is never installed.
"""
