"""Writes training/catalog.jsonl: thousands of spoken requests with the act
lines that answer them, across the apps and sites most people use on a Mac.

    python training/make_catalog.py          # rewrite catalog.jsonl
    python training/make_catalog.py --stats  # and say what is in it

Each row: {"request", "app" (the one in front), "lines", "category",
"group"}. `group` names the action (the app and its lines): every wording of
one action carries the same group, so the split in prepare.py never puts one
wording in training and another in validation.

Where the answers come from, and how far to trust them:

- The tables below (which keys do what in which app) were written by hand
  from the apps' documented shortcuts. They were NOT checked against the
  apps installed on your Mac: versions and languages differ.
  `python training/check_catalog.py` compares them with the menus Freefall
  has actually read from your apps and lists every disagreement.
- Where Freefall itself already reads a request without a model
  (live/quick.py), its reading is the answer, so the data never teaches the
  model something other than what Freefall does.
- The wordings are generated: a handful of ways of saying each action, with
  the things speech adds ("can you ...", "... please"). They are not
  recordings of anyone.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import quote_plus

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from freefall.live import quick  # noqa: E402

OUT = HERE / "catalog.jsonl"
PER_ACTION = 6  # wordings kept for one action

BROWSERS = ["Safari", "Google Chrome", "Arc", "Firefox"]
ANY = ["Finder", "Safari", "Google Chrome", "Notes", "Mail", "Slack", "Visual Studio Code", "Pages", "Messages"]
TEXT_APPS = ["Notes", "Pages", "TextEdit", "Mail", "Microsoft Word", "Notion", "Slack", "Messages"]

# ------------------------------------------------------------------ keys that work in (nearly) every app
EVERYWHERE: list[tuple[str, list[str], list[str]]] = [
    ("cmd+c", ["copy", "copy that", "copy this", "copy it", "copy the selection"], ANY),
    ("cmd+v", ["paste", "paste it", "paste that", "paste here", "paste it here"], ANY),
    ("cmd+x", ["cut", "cut that", "cut this", "cut the selection"], TEXT_APPS),
    ("cmd+z", ["undo", "undo that", "undo the last thing", "take that back"], ANY),
    ("cmd+shift+z", ["redo", "redo that", "redo it"], TEXT_APPS),
    ("cmd+a", ["select all", "select everything", "select it all", "highlight everything"], ANY),
    ("cmd+s", ["save", "save this", "save it", "save the file", "save the document"], TEXT_APPS),
    ("cmd+p", ["print", "print this", "print this page", "print the document"], ANY),
    ("cmd+f", ["find", "find on this page", "search in this page", "find in this document"], ANY),
    ("cmd+m", ["minimize", "minimize this window", "minimize the window", "minimise this"], ANY),
    ("cmd+h", ["hide this app", "hide this window", "hide the app"], ANY),
    ("cmd+option+h", ["hide the other apps", "hide everything else", "hide all other windows"], ANY),
    (
        "cmd+,",
        ["open settings", "open preferences", "show the settings for this app", "open this app's preferences"],
        ANY,
    ),
    ("cmd+space", ["open Spotlight", "show Spotlight", "Spotlight search", "bring up Spotlight"], ANY),
    ("cmd+tab", ["switch apps", "switch to the last app", "go to the previous app", "switch applications"], ANY),
    ("control+up", ["mission control", "show mission control", "open mission control", "show all my windows"], ANY),
    ("control+down", ["show this app's windows", "app expose", "show all windows of this app"], ANY),
    ("control+right", ["next desktop", "go to the next desktop", "swipe left", "move one space to the right"], ANY),
    (
        "control+left",
        ["previous desktop", "go to the previous desktop", "swipe right", "move one space to the left"],
        ANY,
    ),
    ("cmd+shift+3", ["take a screenshot", "screenshot", "screenshot the whole screen", "capture the screen"], ANY),
    ("cmd+shift+4", ["screenshot a selection", "take a screenshot of an area", "capture part of the screen"], ANY),
    ("cmd+shift+5", ["open the screenshot tool", "show the screenshot toolbar", "start a screen recording"], ANY),
    ("cmd+option+escape", ["force quit", "open force quit", "show the force quit window"], ANY),
    ("control+cmd+q", ["lock the screen", "lock my Mac", "lock the computer", "lock it"], ANY),
    ("control+cmd+space", ["open the emoji picker", "show emojis", "emoji keyboard", "insert an emoji"], TEXT_APPS),
    (
        "control+cmd+f",
        ["full screen", "make this full screen", "go full screen", "enter full screen", "exit full screen"],
        ANY,
    ),
    ("cmd+b", ["bold", "make it bold", "bold that", "make the text bold"], TEXT_APPS),
    (
        "cmd+i",
        ["italic", "italics", "make it italic", "italicize that"],
        ["Pages", "TextEdit", "Microsoft Word", "Notion", "Notes"],
    ),
    (
        "cmd+u",
        ["underline", "underline that", "underline it"],
        ["Pages", "TextEdit", "Microsoft Word", "Notion", "Notes"],
    ),
    (
        "cmd+up",
        ["go to the top", "jump to the top", "scroll to the top", "go to the beginning"],
        ["Safari", "Notes", "Pages", "Google Chrome"],
    ),
    (
        "cmd+down",
        ["go to the bottom", "jump to the bottom", "scroll to the bottom", "go to the end"],
        ["Safari", "Notes", "Pages", "Google Chrome"],
    ),
    ("option+backspace", ["delete the last word", "delete that word", "remove the last word"], TEXT_APPS),
    ("enter", ["press enter", "hit enter", "press return", "hit return"], ANY),
    ("escape", ["press escape", "hit escape", "escape"], ANY),
    ("tab", ["press tab", "hit tab", "tab to the next field"], ANY),
    ("volumeup", ["volume up", "turn the volume up", "louder", "turn up the volume"], ANY),
    ("volumedown", ["volume down", "turn the volume down", "quieter", "turn down the volume"], ANY),
    ("mute", ["mute", "mute the sound", "mute the volume", "unmute"], ANY),
]

# ------------------------------------------------------------------ per app: keys and the ways people ask for them
APPS: dict[str, list[tuple[str, list[str]]]] = {
    "Safari": [
        ("cmd+t", ["new tab", "open a new tab", "open another tab"]),
        ("cmd+w", ["close this tab", "close the tab", "close tab"]),
        ("cmd+shift+t", ["reopen the last tab", "reopen the tab I just closed", "bring back the closed tab"]),
        ("cmd+n", ["new window", "open a new window"]),
        ("cmd+shift+n", ["new private window", "open a private window", "private browsing"]),
        ("control+tab", ["next tab", "go to the next tab", "switch to the next tab"]),
        ("control+shift+tab", ["previous tab", "go to the previous tab", "switch to the last tab"]),
        ("cmd+l", ["go to the address bar", "focus the address bar", "select the URL", "click the address bar"]),
        ("cmd+r", ["reload", "refresh", "refresh the page", "reload this page"]),
        ("cmd+[", ["go back", "back", "go back a page", "previous page"]),
        ("cmd+]", ["go forward", "forward", "go forward a page"]),
        ("cmd+d", ["bookmark this page", "add a bookmark", "bookmark this"]),
        ("cmd+y", ["show history", "open history", "show my browsing history"]),
        ("cmd+option+l", ["show downloads", "open downloads", "show my downloads"]),
        ("cmd+=", ["zoom in", "make the page bigger", "make the text bigger"]),
        ("cmd+-", ["zoom out", "make the page smaller", "make the text smaller"]),
        ("cmd+0", ["reset zoom", "actual size", "zoom back to normal"]),
        ("cmd+shift+l", ["show the sidebar", "toggle the sidebar", "hide the sidebar"]),
        ("cmd+shift+r", ["reader mode", "show reader", "open reader view"]),
        ("cmd+shift+\\", ["show all tabs", "tab overview", "show the tab overview"]),
        ("cmd+option+i", ["open the web inspector", "show developer tools", "inspect this page"]),
        ("cmd+shift+b", ["show the favorites bar", "toggle the favorites bar", "hide the favorites bar"]),
        ("cmd+shift+h", ["go to my home page", "go home", "open the home page"]),
    ],
    "Google Chrome": [
        ("cmd+t", ["new tab", "open a new tab", "open another tab"]),
        ("cmd+w", ["close this tab", "close the tab", "close tab"]),
        ("cmd+shift+t", ["reopen the last tab", "reopen the tab I just closed", "bring back the closed tab"]),
        ("cmd+n", ["new window", "open a new window"]),
        ("cmd+shift+n", ["new incognito window", "open an incognito window", "go incognito", "incognito mode"]),
        ("cmd+option+right", ["next tab", "go to the next tab", "switch to the next tab"]),
        ("cmd+option+left", ["previous tab", "go to the previous tab", "switch to the tab on the left"]),
        ("cmd+l", ["go to the address bar", "focus the address bar", "select the URL", "click the address bar"]),
        ("cmd+r", ["reload", "refresh", "refresh the page", "reload this page"]),
        ("cmd+shift+r", ["hard reload", "hard refresh", "reload without the cache"]),
        ("cmd+[", ["go back", "back", "go back a page", "previous page"]),
        ("cmd+]", ["go forward", "forward", "go forward a page"]),
        ("cmd+d", ["bookmark this page", "add a bookmark", "bookmark this"]),
        ("cmd+shift+b", ["show the bookmarks bar", "toggle the bookmarks bar", "hide the bookmarks bar"]),
        ("cmd+option+b", ["open the bookmark manager", "show all bookmarks", "manage bookmarks"]),
        ("cmd+y", ["show history", "open history", "show my browsing history"]),
        ("cmd+shift+j", ["show downloads", "open downloads", "show my downloads", "open the downloads page"]),
        ("cmd+=", ["zoom in", "make the page bigger", "make the text bigger"]),
        ("cmd+-", ["zoom out", "make the page smaller", "make the text smaller"]),
        ("cmd+0", ["reset zoom", "actual size", "zoom back to normal"]),
        ("cmd+option+i", ["open developer tools", "open dev tools", "inspect this page", "show the inspector"]),
        ("cmd+option+j", ["open the JavaScript console", "show the console", "open the console"]),
        ("cmd+option+u", ["view page source", "show the page source", "view source"]),
        ("cmd+shift+backspace", ["clear browsing data", "clear my history", "open clear browsing data"]),
        ("cmd+shift+a", ["search tabs", "search my open tabs", "open tab search"]),
        ("cmd+1", ["go to the first tab", "first tab", "switch to tab one"]),
        ("cmd+9", ["go to the last tab", "last tab", "switch to the last tab"]),
        ("cmd+s", ["save this page", "save the page"]),
    ],
    "Firefox": [
        ("cmd+t", ["new tab", "open a new tab"]),
        ("cmd+w", ["close this tab", "close the tab"]),
        ("cmd+shift+t", ["reopen the last tab", "reopen the closed tab"]),
        ("cmd+shift+p", ["new private window", "open a private window", "private browsing"]),
        ("cmd+l", ["go to the address bar", "focus the address bar"]),
        ("cmd+r", ["reload", "refresh the page"]),
        ("cmd+[", ["go back", "back"]),
        ("cmd+]", ["go forward", "forward"]),
        ("cmd+d", ["bookmark this page", "add a bookmark"]),
        ("cmd+j", ["show downloads", "open downloads"]),
        ("cmd+option+i", ["open developer tools", "open dev tools"]),
        ("cmd+=", ["zoom in"]),
        ("cmd+-", ["zoom out"]),
    ],
    "Arc": [
        ("cmd+t", ["new tab", "open a new tab", "open the command bar"]),
        ("cmd+w", ["close this tab", "close the tab"]),
        ("cmd+shift+t", ["reopen the last tab", "reopen the closed tab"]),
        ("cmd+l", ["go to the address bar", "edit the URL"]),
        ("cmd+r", ["reload", "refresh the page"]),
        ("cmd+s", ["toggle the sidebar", "hide the sidebar", "show the sidebar"]),
        ("cmd+shift+c", ["copy the URL", "copy this page's link", "copy the link"]),
        ("cmd+shift+n", ["new incognito window", "open an incognito window"]),
        ("cmd+[", ["go back", "back"]),
        ("cmd+]", ["go forward", "forward"]),
    ],
    "Finder": [
        ("cmd+n", ["new Finder window", "open a new Finder window", "new window"]),
        ("cmd+shift+n", ["new folder", "make a new folder", "create a folder"]),
        ("cmd+i", ["get info", "show info", "show info for this file"]),
        ("cmd+d", ["duplicate this", "duplicate the file", "make a copy of this file"]),
        ("space", ["quick look", "preview this file", "quick look this"]),
        ("cmd+shift+g", ["go to folder", "open go to folder", "go to a path"]),
        ("cmd+shift+a", ["open Applications", "go to Applications", "show the Applications folder", "show my apps"]),
        ("cmd+shift+d", ["go to the Desktop", "open the Desktop folder", "show the Desktop folder"]),
        ("cmd+option+l", ["go to Downloads", "show Downloads"]),
        ("cmd+shift+o", ["go to Documents", "open Documents", "show my Documents"]),
        ("cmd+shift+h", ["go to my home folder", "open the home folder", "go home"]),
        ("cmd+shift+u", ["open Utilities", "go to Utilities"]),
        ("cmd+shift+r", ["open AirDrop", "show AirDrop"]),
        ("cmd+shift+i", ["open iCloud Drive", "go to iCloud Drive"]),
        ("cmd+shift+f", ["show recents", "open Recents", "go to recent files"]),
        ("cmd+1", ["icon view", "view as icons", "show icons"]),
        ("cmd+2", ["list view", "view as a list", "show as list"]),
        ("cmd+3", ["column view", "view as columns", "show columns"]),
        ("cmd+4", ["gallery view", "view as gallery"]),
        ("cmd+shift+.", ["show hidden files", "toggle hidden files", "hide hidden files"]),
        ("cmd+[", ["go back", "back"]),
        ("cmd+]", ["go forward", "forward"]),
        ("cmd+up", ["go up a folder", "go to the enclosing folder", "open the parent folder"]),
        ("cmd+down", ["open this", "open the selected file", "open the selected folder"]),
        ("enter", ["rename this", "rename the file", "rename this folder"]),
        ("cmd+k", ["connect to server", "open connect to server"]),
        ("cmd+e", ["eject", "eject this disk", "eject the drive"]),
        ("cmd+t", ["new tab", "open a new tab"]),
        ("cmd+option+p", ["show the path bar", "toggle the path bar"]),
        ("cmd+option+s", ["show the sidebar", "hide the sidebar", "toggle the sidebar"]),
        ("cmd+shift+p", ["show the preview pane", "toggle the preview", "hide the preview pane"]),
        ("cmd+j", ["show view options", "open view options"]),
        ("cmd+f", ["search", "find a file", "search this folder"]),
    ],
    "Mail": [
        ("cmd+n", ["new email", "new message", "compose an email", "write a new email", "start a new email"]),
        ("cmd+shift+d", ["send", "send it", "send the email", "send this message"]),
        ("cmd+r", ["reply", "reply to this", "reply to this email"]),
        ("cmd+shift+r", ["reply all", "reply to everyone", "reply to all"]),
        ("cmd+shift+f", ["forward", "forward this", "forward this email"]),
        ("cmd+shift+n", ["check for new mail", "get new mail", "refresh my inbox", "check my mail"]),
        ("control+cmd+a", ["archive", "archive this", "archive this email"]),
        ("cmd+shift+j", ["mark as junk", "this is spam", "move this to junk"]),
        ("cmd+shift+u", ["mark as unread", "mark this unread", "mark as read"]),
        ("cmd+shift+l", ["flag this", "flag this email", "flag it"]),
        ("cmd+shift+a", ["attach a file", "add an attachment", "attach something"]),
        ("cmd+option+f", ["search my mail", "search the mailbox", "search emails"]),
        ("cmd+1", ["go to the inbox", "show my inbox", "open the inbox"]),
    ],
    "Notes": [
        ("cmd+n", ["new note", "make a new note", "create a note", "start a new note"]),
        ("cmd+shift+n", ["new folder", "make a new folder"]),
        ("cmd+option+f", ["search my notes", "search all notes", "find a note"]),
        ("cmd+shift+l", ["make a checklist", "add a checklist", "turn this into a checklist"]),
        ("cmd+shift+t", ["make this a title", "title style", "format as title"]),
        ("cmd+shift+h", ["make this a heading", "heading style", "format as heading"]),
        ("cmd+shift+b", ["body style", "make this body text", "format as body"]),
        ("cmd+option+t", ["insert a table", "add a table", "make a table"]),
        ("cmd+shift+a", ["attach a file", "add an attachment"]),
        ("cmd+k", ["add a link", "insert a link", "link this"]),
        ("cmd+option+s", ["show folders", "hide folders", "toggle the folder list"]),
        ("cmd+1", ["list view", "show notes as a list"]),
        ("cmd+2", ["gallery view", "show notes as a gallery"]),
    ],
    "Messages": [
        ("cmd+n", ["new message", "start a new message", "new conversation", "compose a message"]),
        ("cmd+f", ["search messages", "search my conversations", "find a message"]),
        ("enter", ["send", "send it", "send the message"]),
        ("control+tab", ["next conversation", "go to the next conversation"]),
        ("control+shift+tab", ["previous conversation", "go to the previous conversation"]),
    ],
    "Calendar": [
        ("cmd+n", ["new event", "add an event", "create an event", "make a new event"]),
        ("cmd+t", ["go to today", "show today", "today"]),
        ("cmd+1", ["day view", "show the day", "switch to day view"]),
        ("cmd+2", ["week view", "show the week", "switch to week view"]),
        ("cmd+3", ["month view", "show the month", "switch to month view"]),
        ("cmd+4", ["year view", "show the year", "switch to year view"]),
        ("cmd+right", ["next week", "go forward", "next", "show the next one"]),
        ("cmd+left", ["previous week", "go back", "previous", "show the previous one"]),
        ("cmd+shift+t", ["go to a date", "jump to a date", "go to date"]),
        ("cmd+r", ["refresh my calendars", "refresh", "sync my calendars"]),
        ("cmd+e", ["edit this event", "edit the event"]),
        ("cmd+i", ["show event details", "get info on this event"]),
    ],
    "Reminders": [
        ("cmd+n", ["new reminder", "add a reminder", "create a reminder"]),
        ("cmd+shift+n", ["new list", "make a new list", "create a list"]),
        ("cmd+shift+f", ["flag this", "flag this reminder"]),
        ("cmd+option+s", ["show the sidebar", "hide the sidebar"]),
        ("cmd+]", ["indent this", "indent the reminder", "make this a subtask"]),
        ("cmd+[", ["outdent this", "outdent the reminder"]),
    ],
    "Music": [
        ("space", ["play", "pause", "play the music", "pause the music", "resume", "play or pause"]),
        ("cmd+right", ["next song", "skip this song", "next track", "skip"]),
        ("cmd+left", ["previous song", "go back a song", "previous track", "last song"]),
        ("cmd+up", ["turn the music up", "music louder", "raise the music volume"]),
        ("cmd+down", ["turn the music down", "music quieter", "lower the music volume"]),
        ("cmd+f", ["search", "search for a song", "search my library"]),
        ("cmd+shift+m", ["show the mini player", "switch to the mini player", "mini player"]),
        ("cmd+n", ["new playlist", "make a new playlist", "create a playlist"]),
        ("cmd+l", ["go to the current song", "show the song that is playing"]),
    ],
    "Spotify": [
        ("space", ["play", "pause", "play the music", "pause the music", "resume", "play or pause"]),
        ("cmd+right", ["next song", "skip this song", "next track", "skip"]),
        ("cmd+left", ["previous song", "go back a song", "previous track", "last song"]),
        ("cmd+up", ["turn the music up", "music louder", "raise the Spotify volume"]),
        ("cmd+down", ["turn the music down", "music quieter", "lower the Spotify volume"]),
        ("cmd+l", ["search", "search for a song", "search Spotify", "go to search"]),
        ("cmd+s", ["shuffle", "turn on shuffle", "toggle shuffle", "shuffle this"]),
        ("cmd+r", ["repeat", "turn on repeat", "toggle repeat", "repeat this"]),
        ("option+shift+b", ["like this song", "save this song", "add this to my liked songs"]),
        ("cmd+n", ["new playlist", "make a new playlist", "create a playlist"]),
    ],
    "Photos": [
        ("cmd+shift+i", ["import photos", "import", "import pictures"]),
        ("enter", ["edit this photo", "edit the photo", "open the editor"]),
        ("cmd+r", ["rotate this photo", "rotate it", "rotate the picture"]),
        ("cmd+d", ["duplicate this photo", "duplicate it"]),
        ("cmd+i", ["show info", "get info on this photo", "show the photo details"]),
        ("cmd+f", ["search my photos", "search", "find a photo"]),
        ("cmd+n", ["new album", "make a new album", "create an album"]),
        ("cmd+shift+e", ["export this photo", "export", "export the picture"]),
        ("cmd+l", ["hide this photo", "hide the photo"]),
    ],
    "Preview": [
        ("cmd+=", ["zoom in", "make it bigger"]),
        ("cmd+-", ["zoom out", "make it smaller"]),
        ("cmd+0", ["actual size", "show at actual size"]),
        ("cmd+9", ["zoom to fit", "fit to the window"]),
        ("cmd+l", ["rotate left", "rotate it left", "turn it counterclockwise"]),
        ("cmd+r", ["rotate right", "rotate it right", "turn it clockwise"]),
        ("cmd+shift+a", ["show the markup toolbar", "open markup", "show the annotation tools"]),
        ("cmd+k", ["crop", "crop this", "crop to the selection"]),
        ("cmd+option+c", ["adjust color", "open adjust color", "adjust the colors"]),
        ("cmd+i", ["show the inspector", "open the inspector", "show info"]),
        ("cmd+shift+f", ["start the slideshow", "slideshow", "play a slideshow"]),
    ],
    "Pages": [
        ("cmd+n", ["new document", "start a new document", "create a new document"]),
        ("cmd+shift+s", ["duplicate this document", "duplicate the document"]),
        ("cmd+plus", ["make the text bigger", "bigger font", "increase the font size"]),
        ("cmd+minus", ["make the text smaller", "smaller font", "decrease the font size"]),
        ("cmd+shift+k", ["add a comment", "insert a comment", "comment on this"]),
        ("cmd+shift+w", ["show the word count", "word count", "how many words: show the count"]),
        ("cmd+k", ["add a link", "insert a link", "link this"]),
        ("cmd+;", ["check spelling", "check the spelling", "find the next misspelling"]),
        ("cmd+r", ["show the ruler", "hide the ruler", "toggle the ruler"]),
        ("cmd+shift+\\", ["center this", "center the text", "align center"]),
        ("cmd+shift+[", ["align left", "left align this"]),
        ("cmd+shift+]", ["align right", "right align this"]),
    ],
    "Numbers": [
        ("cmd+n", ["new spreadsheet", "start a new spreadsheet", "create a new spreadsheet"]),
        ("option+down", ["insert a row below", "add a row below", "add a row"]),
        ("option+up", ["insert a row above", "add a row above"]),
        ("option+right", ["insert a column after", "add a column to the right", "add a column"]),
        ("option+left", ["insert a column before", "add a column to the left"]),
        ("cmd+shift+n", ["new sheet", "add a sheet", "add a new sheet"]),
        ("cmd+shift+k", ["add a comment", "insert a comment"]),
    ],
    "Keynote": [
        ("cmd+n", ["new presentation", "start a new presentation", "create a new presentation"]),
        ("cmd+shift+n", ["new slide", "add a slide", "add a new slide"]),
        ("cmd+option+p", ["play the slideshow", "start the presentation", "present", "start the slideshow"]),
        ("cmd+shift+h", ["skip this slide", "hide this slide", "skip the slide"]),
        ("cmd+option+g", ["group these", "group the selection", "group them"]),
        ("cmd+option+shift+g", ["ungroup these", "ungroup the selection", "ungroup"]),
        ("cmd+shift+p", ["show presenter notes", "hide presenter notes", "toggle the presenter notes"]),
        ("cmd+d", ["duplicate this slide", "duplicate the slide", "duplicate this"]),
        ("escape", ["stop the slideshow", "end the presentation", "exit the slideshow"]),
    ],
    "TextEdit": [
        ("cmd+n", ["new document", "start a new document"]),
        ("cmd+shift+t", ["make this plain text", "convert to plain text", "make it rich text"]),
        ("cmd+t", ["show fonts", "open the font panel", "change the font"]),
        ("cmd+plus", ["make the text bigger", "bigger font"]),
        ("cmd+minus", ["make the text smaller", "smaller font"]),
        ("cmd+shift+;", ["check spelling", "show spelling and grammar"]),
    ],
    "Terminal": [
        ("cmd+n", ["new window", "open a new terminal window", "new terminal window"]),
        ("cmd+t", ["new tab", "open a new tab", "new terminal tab"]),
        ("cmd+k", ["clear", "clear the terminal", "clear the screen", "clear everything"]),
        ("cmd+w", ["close this tab", "close the tab"]),
        ("cmd+plus", ["make the text bigger", "bigger font", "zoom in"]),
        ("cmd+minus", ["make the text smaller", "smaller font", "zoom out"]),
        ("cmd+d", ["split the pane", "split this window", "split pane"]),
        ("control+c", ["stop the command", "cancel the command", "interrupt it", "stop what is running"]),
        ("control+r", ["search the history", "search my command history", "reverse search"]),
        ("control+u", ["clear the line", "delete the line", "clear what I typed"]),
        ("control+tab", ["next tab", "go to the next tab"]),
    ],
    "Visual Studio Code": [
        ("cmd+shift+p", ["open the command palette", "command palette", "show all commands"]),
        ("cmd+p", ["quick open", "go to file", "open a file", "find a file"]),
        ("cmd+b", ["toggle the sidebar", "hide the sidebar", "show the sidebar"]),
        ("cmd+shift+e", ["show the explorer", "open the file explorer", "show my files"]),
        ("cmd+shift+f", ["search across files", "search the project", "find in files", "search everywhere"]),
        ("control+shift+g", ["open source control", "show source control", "show the git panel"]),
        ("cmd+shift+x", ["show extensions", "open extensions", "open the extensions panel"]),
        ("cmd+shift+d", ["open run and debug", "show the debug panel", "open the debugger"]),
        ("cmd+n", ["new file", "create a new file", "make a new file"]),
        ("cmd+option+s", ["save all", "save all files", "save everything"]),
        ("cmd+w", ["close this file", "close the editor", "close this tab"]),
        ("cmd+\\", ["split the editor", "split this editor", "open to the side"]),
        ("cmd+/", ["comment this line", "comment this out", "toggle the comment", "uncomment this"]),
        ("shift+option+f", ["format the document", "format this file", "format the code"]),
        ("control+g", ["go to line", "jump to a line", "go to a line number"]),
        ("f12", ["go to definition", "jump to the definition", "show the definition"]),
        ("f2", ["rename this symbol", "rename symbol", "rename this variable"]),
        ("cmd+option+f", ["find and replace", "replace", "open replace"]),
        ("shift+option+down", ["duplicate this line", "copy this line down", "duplicate the line"]),
        ("option+up", ["move this line up", "move the line up"]),
        ("option+down", ["move this line down", "move the line down"]),
        ("cmd+shift+k", ["delete this line", "delete the line", "remove this line"]),
        ("cmd+d", ["select the next occurrence", "select the next match", "add the next match to the selection"]),
        ("f5", ["start debugging", "run the debugger", "start the debugger"]),
        ("f9", ["toggle a breakpoint", "add a breakpoint", "set a breakpoint here"]),
        ("cmd+shift+m", ["show problems", "open the problems panel", "show the errors"]),
        ("cmd+shift+o", ["go to symbol", "jump to a symbol", "find a symbol in this file"]),
        ("cmd+shift+n", ["new window", "open a new window"]),
        ("option+z", ["toggle word wrap", "turn on word wrap", "wrap the lines"]),
        ("cmd+.", ["quick fix", "show quick fixes", "fix this"]),
        ("control+space", ["trigger suggestions", "show suggestions", "autocomplete"]),
    ],
    "Xcode": [
        ("cmd+b", ["build", "build the project", "build it"]),
        ("cmd+r", ["run", "run the app", "build and run", "run the project"]),
        ("cmd+.", ["stop", "stop the app", "stop running"]),
        ("cmd+u", ["run the tests", "test", "run all tests"]),
        ("cmd+shift+k", ["clean", "clean the build", "clean the build folder"]),
        ("cmd+shift+o", ["open quickly", "go to file", "find a file"]),
        ("cmd+0", ["toggle the navigator", "hide the navigator", "show the navigator"]),
        ("cmd+option+0", ["toggle the inspector", "hide the inspector", "show the inspectors"]),
        ("cmd+shift+y", ["toggle the debug area", "show the console", "hide the debug area"]),
        ("cmd+/", ["comment this line", "comment this out", "toggle the comment"]),
        ("cmd+shift+f", ["find in project", "search the project", "search everywhere"]),
        ("control+cmd+j", ["jump to definition", "go to definition"]),
        ("control+i", ["re-indent", "fix the indentation", "indent this properly"]),
        ("cmd+shift+l", ["open the library", "show the library"]),
    ],
    "Slack": [
        ("cmd+k", ["quick switcher", "jump to a channel", "switch channels", "go to a conversation"]),
        ("cmd+n", ["new message", "compose a message", "start a new message"]),
        ("cmd+shift+t", ["show threads", "open threads", "go to threads"]),
        ("cmd+shift+a", ["show all unreads", "open unreads", "go to all unreads"]),
        ("cmd+shift+m", ["show mentions", "open mentions", "show my mentions and reactions"]),
        ("cmd+shift+k", ["open direct messages", "show my DMs", "browse direct messages"]),
        ("cmd+shift+l", ["browse channels", "show all channels", "open the channel browser"]),
        ("cmd+g", ["search Slack", "search", "search messages"]),
        ("cmd+u", ["upload a file", "attach a file", "share a file"]),
        ("cmd+shift+d", ["toggle the sidebar", "hide the sidebar", "show the sidebar"]),
        ("shift+escape", ["mark everything as read", "mark all as read", "mark all messages read"]),
        ("cmd+shift+y", ["set my status", "change my status", "update my status"]),
        ("up", ["edit my last message", "edit the last message"]),
        ("option+shift+down", ["next unread channel", "go to the next unread"]),
        ("option+shift+up", ["previous unread channel", "go to the previous unread"]),
        ("cmd+shift+h", ["start a huddle", "join the huddle", "toggle the huddle"]),
        ("cmd+[", ["go back", "back"]),
        ("cmd+]", ["go forward", "forward"]),
        ("enter", ["send", "send it", "send the message"]),
    ],
    "Discord": [
        ("cmd+k", ["quick switcher", "jump to a channel", "find a server or channel"]),
        ("cmd+shift+m", ["mute myself", "unmute myself", "toggle my mic", "mute my mic"]),
        ("cmd+shift+d", ["deafen", "undeafen", "toggle deafen"]),
        ("shift+escape", ["mark the server as read", "mark this server read"]),
        ("cmd+shift+u", ["upload a file", "attach a file"]),
        ("cmd+e", ["open the emoji picker", "show emojis"]),
        ("cmd+f", ["search", "search this server", "search messages"]),
        ("option+down", ["next channel", "go to the next channel"]),
        ("option+up", ["previous channel", "go to the previous channel"]),
        ("cmd+p", ["show pinned messages", "open pins", "show the pins"]),
        ("cmd+i", ["open my inbox", "show the inbox"]),
        ("up", ["edit my last message", "edit the last message"]),
    ],
    "zoom.us": [
        ("cmd+shift+a", ["mute", "unmute", "mute myself", "unmute myself", "toggle my mic"]),
        ("cmd+shift+v", ["turn off my camera", "turn on my camera", "start my video", "stop my video"]),
        ("cmd+shift+s", ["share my screen", "start screen sharing", "stop sharing my screen"]),
        ("cmd+shift+r", ["start recording", "record the meeting", "stop recording"]),
        ("cmd+shift+h", ["open the chat", "show the chat", "hide the chat"]),
        ("cmd+u", ["show participants", "open the participants list", "who is in the meeting: show the list"]),
        ("cmd+w", ["leave the meeting", "end the meeting", "leave the call"]),
        ("cmd+shift+f", ["full screen", "make the meeting full screen", "exit full screen"]),
        ("option+y", ["raise my hand", "lower my hand", "raise hand"]),
        ("cmd+i", ["invite someone", "open the invite window", "invite people"]),
        ("cmd+shift+w", ["switch to gallery view", "switch to speaker view", "change the view"]),
        ("cmd+j", ["join a meeting", "join meeting"]),
    ],
    "Microsoft Word": [
        ("cmd+n", ["new document", "start a new document", "create a blank document"]),
        ("cmd+e", ["center this", "center the text", "align center"]),
        ("cmd+l", ["align left", "left align this"]),
        ("cmd+r", ["align right", "right align this"]),
        ("cmd+j", ["justify", "justify the text", "justify this paragraph"]),
        ("control+h", ["find and replace", "replace", "open replace"]),
        ("cmd+shift+e", ["track changes", "turn on track changes", "turn off track changes"]),
        ("cmd+option+a", ["add a comment", "insert a comment", "comment on this"]),
        ("cmd+k", ["add a link", "insert a hyperlink", "link this"]),
        ("cmd+enter", ["insert a page break", "add a page break", "start a new page"]),
        ("cmd+shift+.", ["make the text bigger", "bigger font", "increase the font size"]),
        ("cmd+shift+,", ["make the text smaller", "smaller font", "decrease the font size"]),
        ("cmd+shift+l", ["make a bulleted list", "add bullets", "bullet this"]),
        ("cmd+2", ["double space this", "double spacing", "make it double spaced"]),
        ("cmd+1", ["single space this", "single spacing", "make it single spaced"]),
        ("cmd+option+1", ["make this heading one", "heading one", "apply heading 1"]),
        ("cmd+option+2", ["make this heading two", "heading two", "apply heading 2"]),
        ("cmd+shift+s", ["save as", "save a copy", "save this as a new file"]),
    ],
    "Microsoft Excel": [
        ("cmd+n", ["new workbook", "start a new workbook", "create a new spreadsheet"]),
        ("cmd+shift+t", ["sum these", "autosum", "add these up", "insert a sum"]),
        ("cmd+d", ["fill down", "fill this down", "copy the cell down"]),
        ("cmd+r", ["fill right", "fill this to the right", "copy the cell to the right"]),
        ("cmd+1", ["format cells", "open format cells", "format these cells"]),
        ("cmd+t", ["make this a table", "create a table", "insert a table"]),
        ("cmd+shift+f", ["add a filter", "filter this", "toggle the filter"]),
        ("option+right", ["next sheet", "go to the next sheet"]),
        ("option+left", ["previous sheet", "go to the previous sheet"]),
        ("control+;", ["insert today's date", "put in today's date", "add the current date"]),
        ("control+space", ["select the column", "select this column", "select the whole column"]),
        ("shift+space", ["select the row", "select this row", "select the whole row"]),
        ("control+g", ["go to a cell", "go to", "jump to a cell"]),
    ],
    "Microsoft PowerPoint": [
        ("cmd+n", ["new presentation", "start a new presentation"]),
        ("cmd+shift+n", ["new slide", "add a slide", "add a new slide"]),
        ("cmd+shift+enter", ["start the slideshow", "present from the beginning", "play from the start"]),
        ("cmd+enter", ["present from this slide", "start the slideshow here", "play from the current slide"]),
        ("cmd+d", ["duplicate this slide", "duplicate the slide", "duplicate this"]),
        ("cmd+option+g", ["group these", "group the selection"]),
        ("escape", ["end the slideshow", "stop presenting", "exit the slideshow"]),
    ],
    "Microsoft Outlook": [
        ("cmd+n", ["new email", "compose an email", "write a new email"]),
        ("cmd+enter", ["send", "send it", "send the email"]),
        ("cmd+r", ["reply", "reply to this email"]),
        ("cmd+shift+r", ["reply all", "reply to everyone"]),
        ("cmd+j", ["forward", "forward this email"]),
        ("cmd+1", ["go to mail", "show my mail", "open the mail view"]),
        ("cmd+2", ["go to the calendar", "show my calendar", "open the calendar view"]),
        ("cmd+3", ["go to contacts", "show my contacts", "open people"]),
    ],
    "Microsoft Teams": [
        ("cmd+e", ["search", "go to search", "search Teams"]),
        ("cmd+n", ["new chat", "start a new chat", "new message"]),
        ("cmd+1", ["open activity", "show my activity", "go to activity"]),
        ("cmd+2", ["open chat", "go to chat", "show my chats"]),
        ("cmd+3", ["open teams", "go to teams", "show my teams"]),
        ("cmd+4", ["open the calendar", "go to the calendar", "show my calendar"]),
        ("cmd+shift+m", ["mute", "unmute", "mute myself", "toggle my mic"]),
        ("cmd+shift+o", ["turn off my camera", "turn on my camera", "toggle my video"]),
        ("cmd+shift+e", ["share my screen", "share content", "start sharing"]),
        ("cmd+shift+k", ["raise my hand", "lower my hand"]),
        ("cmd+shift+h", ["hang up", "leave the call", "leave the meeting"]),
    ],
    "Notion": [
        ("cmd+n", ["new page", "create a new page", "make a new page"]),
        ("cmd+p", ["search", "search Notion", "find a page", "quick find"]),
        ("cmd+\\", ["toggle the sidebar", "hide the sidebar", "show the sidebar"]),
        ("cmd+shift+l", ["toggle dark mode", "switch to dark mode", "switch to light mode"]),
        ("cmd+[", ["go back", "back"]),
        ("cmd+]", ["go forward", "forward"]),
        ("cmd+shift+m", ["add a comment", "comment on this"]),
        ("cmd+d", ["duplicate this block", "duplicate this"]),
        ("cmd+k", ["add a link", "link this"]),
        ("cmd+option+1", ["make this heading one", "heading one"]),
        ("cmd+option+2", ["make this heading two", "heading two"]),
        ("cmd+option+3", ["make this heading three", "heading three"]),
        ("cmd+option+4", ["make this a to-do", "add a checkbox", "turn this into a to-do"]),
        ("cmd+option+5", ["make this a bullet", "bulleted list", "turn this into a bullet list"]),
        ("cmd+option+6", ["make this a numbered list", "numbered list"]),
        ("cmd+option+7", ["make this a toggle", "toggle list"]),
        ("cmd+option+8", ["make this a code block", "code block"]),
        ("cmd+e", ["inline code", "format as code", "make this inline code"]),
    ],
    "Obsidian": [
        ("cmd+n", ["new note", "create a new note", "make a new note"]),
        ("cmd+o", ["quick switcher", "open a note", "find a note", "switch notes"]),
        ("cmd+p", ["open the command palette", "command palette"]),
        ("cmd+shift+f", ["search all notes", "search the vault", "search everywhere"]),
        ("cmd+g", ["open the graph view", "show the graph"]),
        ("cmd+e", ["toggle reading view", "switch to edit mode", "switch to reading mode"]),
        ("cmd+option+left", ["go back", "back"]),
        ("cmd+option+right", ["go forward", "forward"]),
        ("cmd+k", ["add a link", "insert a link"]),
        ("cmd+l", ["toggle the checkbox", "check this off", "make this a task"]),
    ],
    "Figma": [
        ("v", ["move tool", "select the move tool", "switch to the move tool"]),
        ("f", ["frame tool", "select the frame tool", "draw a frame"]),
        ("r", ["rectangle tool", "draw a rectangle", "select the rectangle tool"]),
        ("o", ["ellipse tool", "draw a circle", "select the ellipse tool"]),
        ("l", ["line tool", "draw a line", "select the line tool"]),
        ("t", ["text tool", "add text", "select the text tool"]),
        ("p", ["pen tool", "select the pen tool", "switch to the pen"]),
        ("h", ["hand tool", "select the hand tool", "switch to the hand"]),
        ("c", ["comment tool", "add a comment", "switch to comments"]),
        ("shift+1", ["zoom to fit", "fit everything on screen", "show the whole canvas"]),
        ("cmd+0", ["zoom to 100 percent", "actual size", "zoom to one hundred percent"]),
        ("cmd+g", ["group these", "group the selection", "group them"]),
        ("cmd+shift+g", ["ungroup these", "ungroup the selection", "ungroup"]),
        ("cmd+d", ["duplicate this", "duplicate the selection", "duplicate it"]),
        ("cmd+option+k", ["make this a component", "create a component", "turn this into a component"]),
        ("cmd+\\", ["hide the interface", "show the interface", "toggle the UI"]),
        ("option+1", ["show layers", "open the layers panel"]),
        ("option+2", ["show assets", "open the assets panel"]),
        ("shift+r", ["show rulers", "hide rulers", "toggle the rulers"]),
        ("cmd+option+c", ["copy the properties", "copy the style", "copy properties"]),
        ("cmd+option+v", ["paste the properties", "paste the style", "paste properties"]),
        ("shift+a", ["add auto layout", "auto layout", "make this auto layout"]),
        ("]", ["bring to front", "bring this to the front", "move this to the top layer"]),
        ("[", ["send to back", "send this to the back", "move this to the bottom layer"]),
        ("cmd+/", ["quick actions", "open quick actions", "search the menus"]),
        ("shift+h", ["flip horizontal", "flip this horizontally"]),
        ("shift+v", ["flip vertical", "flip this vertically"]),
        ("cmd+shift+e", ["export", "export this", "export the selection"]),
    ],
    "WhatsApp": [
        ("cmd+n", ["new chat", "start a new chat", "new message"]),
        ("cmd+f", ["search", "search my chats", "find a chat"]),
        ("cmd+shift+n", ["new group", "create a group", "make a new group"]),
        ("cmd+shift+m", ["mute this chat", "mute the chat", "unmute this chat"]),
        ("cmd+shift+u", ["mark as unread", "mark this chat unread"]),
        ("control+tab", ["next chat", "go to the next chat"]),
        ("control+shift+tab", ["previous chat", "go to the previous chat"]),
        ("enter", ["send", "send it", "send the message"]),
    ],
    "Calculator": [
        ("escape", ["clear", "clear the calculator", "clear it"]),
        ("cmd+1", ["basic mode", "switch to the basic calculator"]),
        ("cmd+2", ["scientific mode", "switch to the scientific calculator"]),
        ("cmd+3", ["programmer mode", "switch to the programmer calculator"]),
    ],
    "Activity Monitor": [
        ("cmd+1", ["show CPU", "open the CPU tab", "show CPU usage"]),
        ("cmd+2", ["show memory", "open the memory tab", "show memory usage"]),
        ("cmd+3", ["show energy", "open the energy tab"]),
        ("cmd+4", ["show disk", "open the disk tab"]),
        ("cmd+5", ["show network", "open the network tab"]),
        ("cmd+option+f", ["search processes", "find a process", "search"]),
    ],
    "VLC": [
        ("space", ["play", "pause", "play the video", "pause the video", "resume"]),
        ("cmd+f", ["full screen", "make it full screen", "exit full screen"]),
        ("cmd+up", ["volume up in VLC", "make the video louder", "turn the video up"]),
        ("cmd+down", ["volume down in VLC", "make the video quieter", "turn the video down"]),
        ("cmd+option+down", ["mute the video", "mute VLC"]),
        ("cmd+o", ["open a file", "open a video", "open file"]),
        ("cmd+right", ["next video", "next in the playlist", "skip to the next one"]),
        ("cmd+left", ["previous video", "previous in the playlist"]),
        ("cmd+option+right", ["skip forward", "jump ahead", "fast forward a bit"]),
        ("cmd+option+left", ["skip back", "jump back", "rewind a bit"]),
        ("cmd+.", ["stop the video", "stop playback", "stop"]),
    ],
    "QuickTime Player": [
        ("space", ["play", "pause", "play the video", "pause the video"]),
        ("control+cmd+n", ["new screen recording", "record my screen", "start a screen recording"]),
        ("cmd+option+n", ["new movie recording", "record a video", "record from the camera"]),
        ("control+option+cmd+n", ["new audio recording", "record audio", "record my voice"]),
        ("cmd+t", ["trim this", "trim the video", "open trim"]),
        ("cmd+l", ["loop this", "loop the video", "turn on loop"]),
        ("cmd+i", ["show the inspector", "show movie info"]),
        ("cmd+shift+l", ["rotate left", "rotate the video left"]),
        ("cmd+shift+r", ["rotate right", "rotate the video right"]),
    ],
    "System Settings": [
        ("cmd+f", ["search settings", "search", "find a setting"]),
        ("cmd+[", ["go back", "back"]),
        ("cmd+]", ["go forward", "forward"]),
    ],
    "Maps": [
        ("cmd+f", ["search", "search for a place", "find a place"]),
        ("cmd+r", ["get directions", "directions", "show directions"]),
        ("cmd+l", ["show my location", "where am I: show my location", "go to my current location"]),
        ("cmd+=", ["zoom in"]),
        ("cmd+-", ["zoom out"]),
        ("cmd+t", ["new tab", "open a new tab"]),
    ],
}
APPS["Cursor"] = [row for row in APPS["Visual Studio Code"] if row[0] not in ("f5", "f9")]

# ------------------------------------------------------------------ apps to open, sites to go to, things to look up
OPEN_APPS = [
    "Safari", "Google Chrome", "Firefox", "Arc", "Finder", "Mail", "Notes", "Messages", "Calendar", "Reminders",
    "Music", "Spotify", "Photos", "Preview", "Pages", "Numbers", "Keynote", "TextEdit", "Terminal",
    "Visual Studio Code", "Xcode", "Slack", "Discord", "Microsoft Word", "Microsoft Excel", "Microsoft PowerPoint",
    "Microsoft Outlook", "Microsoft Teams", "Notion", "Obsidian", "Figma", "WhatsApp", "Telegram", "ChatGPT", "Claude",
    "System Settings", "App Store", "Maps", "FaceTime", "Calculator", "Activity Monitor", "VLC", "QuickTime Player",
    "Contacts", "Weather", "Clock", "Stocks", "Books", "Podcasts", "News", "Home", "Shortcuts", "Freeform",
    "Voice Memos", "Photo Booth", "Font Book", "Disk Utility", "Console", "Cursor", "Docker", "Postman", "1Password",
    "Signal", "Linear", "Zed", "Raycast",
]  # fmt: skip
SITES = {
    "YouTube": "https://www.youtube.com", "Google": "https://www.google.com", "Gmail": "https://mail.google.com",
    "Google Drive": "https://drive.google.com", "Google Docs": "https://docs.google.com",
    "Google Calendar": "https://calendar.google.com", "Google Maps": "https://www.google.com/maps",
    "Facebook": "https://www.facebook.com", "Instagram": "https://www.instagram.com", "X": "https://x.com",
    "Reddit": "https://www.reddit.com", "LinkedIn": "https://www.linkedin.com", "Wikipedia": "https://www.wikipedia.org",
    "Amazon": "https://www.amazon.com", "Netflix": "https://www.netflix.com", "GitHub": "https://github.com",
    "Hacker News": "https://news.ycombinator.com", "Twitch": "https://www.twitch.tv", "TikTok": "https://www.tiktok.com",
    "Pinterest": "https://www.pinterest.com", "eBay": "https://www.ebay.com", "Stack Overflow": "https://stackoverflow.com",
    "Hugging Face": "https://huggingface.co", "ChatGPT": "https://chatgpt.com", "Claude": "https://claude.ai",
    "Spotify": "https://open.spotify.com", "Apple": "https://www.apple.com", "Microsoft": "https://www.microsoft.com",
    "Notion": "https://www.notion.so", "Figma": "https://www.figma.com", "Dropbox": "https://www.dropbox.com",
    "PayPal": "https://www.paypal.com", "Airbnb": "https://www.airbnb.com", "Booking.com": "https://www.booking.com",
    "IMDb": "https://www.imdb.com", "ESPN": "https://www.espn.com", "BBC": "https://www.bbc.com",
    "CNN": "https://www.cnn.com", "The New York Times": "https://www.nytimes.com", "Medium": "https://medium.com",
    "Substack": "https://substack.com", "arXiv": "https://arxiv.org", "Coursera": "https://www.coursera.org",
    "Duolingo": "https://www.duolingo.com", "Canva": "https://www.canva.com", "Zoom": "https://zoom.us",
    "Slack": "https://slack.com", "Trello": "https://trello.com", "Vercel": "https://vercel.com",
    "Yahoo": "https://www.yahoo.com", "Walmart": "https://www.walmart.com", "Etsy": "https://www.etsy.com",
    "Disney Plus": "https://www.disneyplus.com", "Prime Video": "https://www.primevideo.com",
    "SoundCloud": "https://soundcloud.com", "Quora": "https://www.quora.com", "Yelp": "https://www.yelp.com",
    "Tripadvisor": "https://www.tripadvisor.com", "Expedia": "https://www.expedia.com", "Uber": "https://www.uber.com",
}  # fmt: skip
WEB_Q = [
    "the weather tomorrow", "flights to Tokyo", "best noise cancelling headphones", "how to tie a tie", "nearest pharmacy",
    "python list comprehension", "the capital of Australia", "NBA scores", "how many ounces in a cup",
    "restaurants near me", "what time is it in London", "the latest iPhone", "how to boil an egg", "movie showtimes",
    "translate hello to Spanish", "bitcoin price", "the population of India", "how to write a cover letter",
    "easy dinner recipes", "the news today", "how to reset a router", "who won the World Cup", "used cars for sale",
    "the meaning of serendipity", "git rebase vs merge", "how to meditate", "cheap hotels in Paris",
    "symptoms of the flu", "best laptops for students", "how to change a tire", "the exchange rate for euros",
    "DGX Spark review", "vLLM documentation", "how to make sourdough", "the tallest building in the world",
    "train times to Boston", "standing desk reviews", "how to learn Spanish", "the speed of light", "marathon training plan",
]  # fmt: skip
YT_Q = [
    "lofi beats", "Mr. Brightside", "how to cook rice", "Lex Fridman", "yoga for beginners", "the Beatles",
    "guitar lessons", "a Python tutorial", "Taylor Swift", "ocean sounds", "Bohemian Rhapsody", "meditation music",
    "a ten minute workout", "the latest Apple keynote", "Coldplay", "how to draw a face", "jazz for studying",
    "Daft Punk", "funny cat videos", "a documentary about space", "Billie Eilish", "piano music", "the news",
    "how to juggle", "Radiohead", "a TED talk about happiness", "rain sounds for sleeping", "Kendrick Lamar",
    "chess openings", "Hans Zimmer",
]  # fmt: skip
SEARCHES = {
    "Amazon": ("https://www.amazon.com/s?k=", ["a USB C cable", "running shoes", "a desk lamp", "AA batteries", "a phone case", "a water bottle", "noise cancelling headphones", "a mechanical keyboard", "coffee beans", "a yoga mat", "a monitor stand", "a backpack"]),
    "Wikipedia": ("https://en.wikipedia.org/w/index.php?search=", ["the Roman Empire", "photosynthesis", "Alan Turing", "the Moon landing", "Lisbon", "black holes", "the French Revolution", "Marie Curie", "the Great Wall of China", "machine learning", "the Pacific Ocean", "Leonardo da Vinci"]),
    "Google Maps": ("https://www.google.com/maps/search/", ["coffee shops", "the nearest gas station", "sushi restaurants", "a pharmacy", "the airport", "a gym", "parking", "an ATM", "the train station", "a supermarket"]),
    "Reddit": ("https://www.reddit.com/search/?q=", ["mechanical keyboards", "home espresso", "local LLMs", "travel tips for Japan", "beginner running", "standing desks", "budget laptops", "meal prep"]),
    "GitHub": ("https://github.com/search?q=", ["vllm", "llama.cpp", "a markdown editor", "react table", "whisper", "a python web framework", "dotfiles", "a terminal emulator"]),
}  # fmt: skip
CLICKS = [
    "Sign in", "Log in", "Sign up", "Submit", "Send", "Next", "Back", "Continue", "Cancel", "OK", "Done", "Save",
    "Search", "Add to Cart", "Download", "Share", "Subscribe", "Accept", "Close", "Edit", "Play", "Skip Ad",
    "Settings", "Upload", "Apply", "Confirm", "Reply", "Compose", "New Chat", "Create", "Install", "Open", "Allow",
    "Not Now", "Learn More", "View All", "Show More", "Get Started", "Add", "Copy Link",
]  # fmt: skip
TYPED = [
    "hello world", "thank you", "see you tomorrow", "on my way", "sounds good", "I will call you later",
    "let me check and get back to you", "good morning", "happy birthday", "meeting at three", "yes that works",
    "no problem", "can we reschedule", "running five minutes late", "the quick brown fox", "best regards",
    "what time works for you", "I agree", "please send the file", "talk soon",
]  # fmt: skip
NOISE = [
    "Speed I think.", "Ha ha ha.", "People say it.", "Mm-hmm, yeah.", "so anyway I was telling him about the trip",
    "and that's why the market moved the way it did yesterday", "thanks", "thank you", "okay", "all right then",
    "I don't know", "let me think", "hmm", "that's interesting", "oh wow", "no way", "yeah exactly", "right, right",
    "welcome back to the channel", "don't forget to like and subscribe", "in today's video we're going to look at",
    "and the crowd goes wild", "this episode is sponsored by", "coming up after the break", "as I was saying",
    "so the thing about that is", "it was a long day", "we should get lunch sometime", "did you see the game last night",
    "I'll have the same", "what do you think about that", "that makes sense", "good point", "I was just about to say",
    "the weather has been strange lately", "one two three testing", "can you hear me", "sorry, go ahead", "never mind",
    "hold on a second", "what was I saying", "it's getting late", "I need more coffee", "that's so funny",
    "he said he would call back", "let's talk about it tomorrow", "anyway", "so yeah", "you know what I mean",
    "it is what it is", "I can't believe it", "tell me about it", "fair enough", "we'll see", "nice",
    "and then she left", "the meeting ran long", "they moved the deadline again", "I forgot my umbrella", "bless you",
]  # fmt: skip
QUESTIONS = [
    "what is on this page", "what does this say", "what app is this", "can you read this to me", "what is this error",
    "summarize this page", "what am I looking at", "how many tabs do I have open", "what does this button do",
    "explain this to me", "what is the title of this page", "who sent this email", "what time is this meeting",
    "is this the right file", "what is the price here", "what does this chart show", "which window is in front",
    "what is selected", "tell me what you see", "describe the screen",
]  # fmt: skip

LEADS = ["", "", "", "please ", "can you ", "could you ", "I want to ", "go ahead and ", "now ", "okay, ", "hey, "]
TAILS = ["", "", "", "", " please", " for me", " now", " real quick"]
# What goes in front of a name ("next tab", "bold") instead: "can you next tab" is not something anyone says.
NAME_LEADS = ["", "", "okay, ", "hey, "]
NAME_TAILS = ["", "", " please"]
VERBS = frozenset(
    """open close show hide go make switch search find start stop turn toggle take bring put select copy paste cut undo
    redo save print zoom reload refresh bookmark reopen add insert create send reply forward archive mark flag attach
    check get play pause skip mute unmute run build clean comment format rename duplicate delete move split clear share
    record raise lower leave join invite group ungroup export import edit rotate crop trim loop lock press hit type write
    click tap launch quit exit google look pull jump focus view set change upload browse end present sum fill filter
    center align justify track eject connect minimize minimise capture screenshot scroll deafen undeafen like shuffle
    repeat trigger fix inspect enter resume indent outdent convert draw flip highlight italicize underline uncomment
    remove sync compose test""".split()
)


def _pick(seed: str, options: list[str]) -> str:
    return options[int(hashlib.sha256(seed.encode()).hexdigest()[:8], 16) % len(options)]


def wordings(phrases: list[str], seed: str, n: int = PER_ACTION) -> list[str]:
    """`n` ways of saying one action: its phrasings, with what speech adds
    around a request, written the way a recognizer writes it."""
    out: list[str] = []
    i = 0
    while len(out) < n and i < n * 6:
        base = phrases[i % len(phrases)]
        said_as_order = base.split()[0].lower() in VERBS
        leads, tails = (LEADS, TAILS) if said_as_order else (NAME_LEADS, NAME_TAILS)
        lead = _pick(f"{seed}|{i}|lead", leads) if i >= len(phrases) else ""
        tail = _pick(f"{seed}|{i}|tail", tails) if i >= len(phrases) else ""
        if lead.strip() in ("can you", "could you", "I want to") and tail:
            tail = ""
        text = f"{lead}{base}{tail}"
        style = int(hashlib.sha256(f"{seed}|{i}|style".encode()).hexdigest()[:2], 16) % 4
        if style == 0:
            text = text[:1].upper() + text[1:] + "."
        elif style == 1:
            text = text[:1].upper() + text[1:] + ("?" if lead.strip() in ("can you", "could you") else "")
        elif style == 2:
            text = text[:1].upper() + text[1:]
        if text.lower().rstrip(".?") not in {o.lower().rstrip(".?") for o in out}:
            out.append(text)
        i += 1
    return out


def rows() -> list[dict]:
    out: list[dict] = []
    seen: set[tuple[str, str]] = set()
    changed = Counter()

    def add(request: str, app: str, lines: list[str], category: str, check: bool = True) -> None:
        key = (request.lower(), app.lower())
        if key in seen:
            return
        if check and lines and category != "app":
            # Outside the per-app tables, what Freefall itself does with
            # these words when it needs no model is the answer (a link it
            # writes its own way, a pause it adds). Never a name it only
            # guessed to be an app: the agent checks those against what is
            # installed and hands the rest to the model.
            plan = quick.plan(request, platform="macos", app=app, width=1280, height=800)
            sure = (
                plan is not None
                and not plan.stop
                and plan.lines
                and all(not l.startswith("open ") or l[6:7] in ("h", "~", "/") or l in lines for l in plan.lines)
            )
            if sure and _norm(plan.lines) != _norm(lines):
                changed[category] += 1
                lines = list(plan.lines)
        seen.add(key)
        # Things that are no request have no action in common: each is its own group.
        what = "|".join(_norm(lines)) if lines else request.lower()
        group = hashlib.sha256(f"{category}|{app}|{what}".encode()).hexdigest()[:12]
        out.append({"request": request, "app": app, "lines": lines, "category": category, "group": group})

    for keys, phrases, apps in EVERYWHERE:
        for app in apps[:4] if len(apps) > 4 else apps:
            for text in wordings(phrases, f"sys|{keys}|{app}", 4):
                add(text, app, [f"press {keys}"], "system")
    for app, table in APPS.items():
        for keys, phrases in table:
            for text in wordings(phrases, f"{app}|{keys}"):
                add(text, app, [f"press {keys}"], "app")
    for i, app in enumerate(OPEN_APPS):
        front = ANY[i % len(ANY)]
        if front == app:
            front = "Finder" if app != "Finder" else "Safari"
        for text in wordings(
            [f"open {app}", f"launch {app}", f"switch to {app}", f"start {app}", f"bring up {app}"], f"open|{app}", 5
        ):
            add(text, front, [f'open "{app}"'], "open-app")
        for text in wordings([f"quit {app}", f"close {app}", f"exit {app}"], f"quit|{app}", 3):
            add(text, front, [f'open "{app}"', "wait 700", "press cmd+q"], "quit-app")
    for i, (site, link) in enumerate(SITES.items()):
        front = BROWSERS[i % len(BROWSERS)]
        for text in wordings(
            [f"go to {site}", f"open {site}", f"take me to {site}", f"pull up {site}"], f"site|{site}", 4
        ):
            add(text, front, [f'open "{link}"'], "site")
    for i, q in enumerate(WEB_Q):
        front = BROWSERS[i % len(BROWSERS)]
        link = "https://www.google.com/search?q=" + quote_plus(q)
        for text in wordings(
            [f"google {q}", f"search the web for {q}", f"search for {q} on Google", f"look up {q} online"],
            f"web|{q}",
            4,
        ):
            add(text, front, [f'open "{link}"'], "web-search")
    for i, q in enumerate(YT_Q):
        front = BROWSERS[i % len(BROWSERS)]
        link = "https://www.youtube.com/results?search_query=" + quote_plus(q)
        for text in wordings(
            [f"play {q} on YouTube", f"search YouTube for {q}", f"find {q} on YouTube", f"put on {q} on YouTube"],
            f"yt|{q}",
            4,
        ):
            add(text, front, [f'open "{link}"'], "youtube")
    for site, (base, queries) in SEARCHES.items():
        for i, q in enumerate(queries):
            front = BROWSERS[i % len(BROWSERS)]
            link = base + quote_plus(q)
            for text in wordings(
                [f"search {site} for {q}", f"look up {q} on {site}", f"find {q} on {site}"], f"{site}|{q}", 3
            ):
                add(text, front, [f'open "{link}"'], "site-search", check=False)
    for i, label in enumerate(CLICKS):
        front = (BROWSERS + ["Mail", "Slack", "Notes"])[i % 7]
        for text in wordings(
            [f"click {label}", f"click the {label} button", f"press the {label} button", f"tap {label}"],
            f"click|{label}",
            4,
        ):
            add(text, front, [f'click @"{label}"'], "click", check=False)
    for i, said in enumerate(TYPED):
        front = TEXT_APPS[i % len(TEXT_APPS)]
        for text in wordings([f"type {said}", f"write {said}", f"type out {said}"], f"type|{said}", 3):
            add(text, front, [f'type "{said}"'], "type", check=False)
        add(f"type {said} and press enter", front, [f'type "{said}"', "press enter"], "type", check=False)
    for i, app in enumerate(BROWSERS * 3):
        site, link = list(SITES.items())[(i * 7) % len(SITES)]
        for text in wordings(
            [f"open {app} and go to {site}", f"launch {app} and open {site}"], f"chain|{app}|{site}", 2
        ):
            add(text, "Finder", [f'open "{app}"', "wait 700", f'open "{link}"'], "chain")
    for i, text in enumerate(NOISE):
        add(text, ANY[i % len(ANY)], [], "noise", check=False)
    for i, q in enumerate(QUESTIONS):
        add(q[:1].upper() + q[1:] + "?", ANY[i % len(ANY)], [], "question", check=False)
        add(q, ANY[(i + 3) % len(ANY)], [], "question", check=False)
    rows.changed = changed  # type: ignore[attr-defined]
    return out


def _norm(lines: list[str]) -> tuple[str, ...]:
    import prepare

    return prepare.norm(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stats", action="store_true")
    a = p.parse_args()
    data = rows()
    with OUT.open("w", encoding="utf-8") as f:
        for row in data:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(data)} requests, {len({r['group'] for r in data})} distinct actions, to {OUT.name}")
    if a.stats:
        for name, n in Counter(r["category"] for r in data).most_common():
            print(f"  {name:12} {n}")
        print(
            "  apps:", len({r["app"] for r in data}), "| answers taken from Freefall's own reading:", dict(rows.changed)
        )


if __name__ == "__main__":
    main()
