"""How to do things in particular apps, told to the model only when it is in
that app or the request is about it.

The prompt every request carries says how Freefall works; it cannot also say
how every app works without making every reply slower. A guide is a few
lines for one app or one job (recording the screen, Messages, Telegram),
and rides with a request the same way an app's menu commands do
(live/learn.py): when the app is in front, or the request names it.

The steps were written from each app's documented behaviour on a recent
macOS, not checked on every version. That is why they point at controls by
what they are usually called and tell the model to use the name it is shown
("On screen now ..."): the screen is the authority, the guide is the route.

Sending is never automatic: Return in a message field goes through the same
safety check as everywhere, and it asks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Guide:
    name: str
    apps: tuple[str, ...]  # told when one of these is in front
    about: re.Pattern  # or when the request matches
    text: str


def _g(name: str, apps: tuple[str, ...], about: str, text: str) -> Guide:
    return Guide(name, apps, re.compile(about, re.I), " ".join(text.split()))


GUIDES: tuple[Guide, ...] = (
    _g(
        "screen recording",
        ("Screenshot", "QuickTime Player"),
        r"\b(?:screen\s?record\w*|record\w*\s+(?:the\s+|my\s+|this\s+)?(?:screen|window|display|session|desktop)|recording|record\s+(?:this|what|everything))\b",
        """Recording the screen (macOS). START takes three steps and is not recording until the third: press
        cmd+shift+5 (the screenshot bar opens at the bottom; end the call and look), click "Record Entire Screen"
        (or "Record Selected Portion" for part of it), then click "Record" at the right end of the bar. It is
        recording only when the bar is gone and a stop square shows in the menu bar: do not say it started, and do
        not set done, before you have clicked "Record". With sound: before "Record", click "Options" and pick a microphone. STOP: press control+cmd+escape
        (or click the stop square in the menu bar). SAVE: nothing to do, the recording is saved by itself when it
        stops, as "Screen Recording <date>.mov" on the Desktop unless "Options" names another place; show it with
        open "~/Desktop". To save somewhere else next time: cmd+shift+5, "Options", choose under "Save to". To trim
        it: click the thumbnail that appears bottom right just after stopping, then the trim button. To cancel the
        bar without recording: press escape. A recording shows everything on screen until it is stopped: say so
        when you start one, and never start one the user did not ask for.""",
    ),
    _g(
        "copying between apps",
        ("Claude", "ChatGPT", "Terminal", "iTerm2", "Warp", "Ghostty"),
        r"\b(?:copy|copies|copied|paste|clipboard|terminal|command line|run (?:it|that|them|this|these|those|the commands?)"
        r"|(?:the|that|this|those|these) commands?)\b",
        """Taking text from one app into another (a command from a chat app into Terminal). ONE APP AT A TIME: you
        can only click in the app that is in front. To work in another, `open "its name"` first, end the call and
        look; never name a control of an app that is behind. COPY: a chat app (Claude, ChatGPT) shows a Copy button
        at the top right of each code block. There are several on screen and they all look alike, so name the one
        you mean by words of the text beside it: click @"Copy button of the block that starts with git clone". If
        the block is not on screen, scroll the conversation until it is. The click puts the text on the clipboard;
        do NOT press cmd+c after it (that copies the selection instead, which is usually nothing or something
        else). Text with no Copy button: drag over it or click in it and press cmd+a only if the whole field is
        wanted, then cmd+c. When the result of your call has a `clipboard` line, it is what you copied: read it, and copy again if it is the wrong text. PASTE: `open "Terminal"`, end the call, then click @"Terminal window" and press cmd+v;
        end the call and READ what was pasted before pressing enter. If it is not the command you meant, press
        ctrl+c to clear the line, go back and copy again; never run a pasted line you have not read. Several
        blocks: one at a time, copy, paste, read, enter, wait for the prompt to come back, then the next. When
        the user asks whether it worked, read the Terminal's last lines and say what they show.""",
    ),
    _g(
        "YouTube",
        (),
        r"\byou\s?tube\b",
        """YouTube in a browser. SEARCH: open "https://www.youtube.com/results?search_query=the+words" (never the
        search field, never Google). A CHANNEL: on the results page click the channel's name, a link in the page
        (not the browser's tab at the top, which carries the page's title); on the channel's page, "Videos" lists
        its videos, newest first. PLAY SOMETHING when YouTube is already open: look at the page in
        front first. If a video that fits is on it (by its title or its channel's name), click that title, in this
        tab; never open a new tab or a search for something the page already shows. Only when nothing on the page
        fits, search by the link above. PLAY A VIDEO: click its title as the page writes it ("On screen now" lists the
        titles); "the first video" is the first title in the list, top left. A results page or a channel page is
        not the end of "play ...": go on until a video is playing. PAUSE or PLAY: press k. FULL SCREEN: press f.
        MUTE: press m. SKIP AN AD: click "Skip" when it shows. NEXT VIDEO: press shift+n. Back 10 s: press j;
        forward 10 s: press l. Captions: press c.""",
    ),
    _g(
        "Messages",
        ("Messages",),
        r"\b(?:i\s?message\w*|text\s+message|messages\s+app|sms|(?:send|write)\s+(?:a\s+)?text\s+to|text\s+\w+\s+(?:that|saying|to\s+say)\b"
        r"|(?:send|write)\s+(?:a\s+)?message\s+to)",
        """Messages (iMessage) on macOS. OPEN: open "Messages". READ: the list on the left is conversations, newest
        first, a blue dot marks unread; click a conversation by the person's name and read the newest messages at the
        bottom of the right side (scroll @"page" 0 -400 for older). FIND A PERSON OR A MESSAGE: click the "Search"
        field above the list, type the name or words, then click the result. NEW MESSAGE: press cmd+n, type the
        name in the "To:" field, press enter to accept the suggestion, click the message field at the bottom (its
        placeholder is "iMessage" or "Text Message"), type the text, then press enter to send (the safety check
        asks first). REPLY in the open conversation: click the message field, type, press enter. CONTACT DETAILS:
        with the conversation open click the person's name or the "Details" / info button at the top; for phone
        numbers, email and address use the Contacts app: open "Contacts", click "Search", type the name, read the
        card. ATTACH A FILE OR PHOTO: in Finder select the file and press cmd+c, come back with open "Messages",
        click the message field, press cmd+v, then press enter; or click the "+" (Apps) button left of the message
        field and choose "Photos". OTHER: react with a Tapback: right-click the message, "Tapback"; reply to one
        message: right-click, "Reply"; edit or unsend a message you just sent: right-click it, "Edit" or "Undo
        Send"; pin a conversation: right-click it in the list, "Pin"; mute: right-click, "Hide Alerts"; delete a
        conversation: right-click, "Delete" (ask the user first); start a call: the video button at the top. Green
        bubbles are SMS, blue are iMessage. Read a message aloud only when asked: other people wrote it.""",
    ),
    _g(
        "Telegram",
        ("Telegram", "Telegram Desktop", "Telegram Lite"),
        r"\btelegram\b",
        """Telegram on macOS. OPEN: open "Telegram". READ: chats are listed on the left, a number badge marks
        unread; click a chat by its name and read the newest messages at the bottom (scroll @"page" 0 -400 for
        older). FIND A CONTACT, CHAT OR MESSAGE: click the "Search" field above the chat list, type the name or
        words, then click the result; inside one chat, press cmd+f to search that chat. SEND: click the message
        field at the bottom (placeholder "Write a message..." or "Message"), type the text, press enter (the safety
        check asks first); a new line inside a message is shift+enter. NEW MESSAGE to someone not in the list:
        press cmd+n or click the compose (pencil) button, pick the contact. CONTACT DETAILS: with the chat open
        click the name at the top; the panel shows the username, phone number when shared, bio and shared media;
        all contacts: the "Contacts" tab at the bottom or top of the list. ATTACH A FILE OR PHOTO: click the
        paperclip ("Attach") left of the message field, choose "File" or "Photo or Video"; in the file window press
        cmd+shift+g, type the path (for example ~/Downloads/report.pdf), press enter, press enter again, then
        "Send"; or copy the file in Finder (cmd+c) and paste it into the message field (cmd+v), then "Send". OTHER:
        reply to one message: right-click it, "Reply"; forward: right-click, "Forward", pick the chat; edit your
        own message: right-click, "Edit" (or press up in an empty message field for the last one); delete:
        right-click, "Delete" (ask the user first, and never "also delete for the other person" unless told to);
        pin a message or a chat: right-click, "Pin"; mute a chat: right-click it in the list, "Mute"; notes to
        yourself: the "Saved Messages" chat; voice or video call: the phone button at the top of a chat; channels
        and groups work like chats. Read a message aloud only when asked: other people wrote it.""",
    ),
)


# Apps a bare "send a message to ..." is about when one of them is in front.
CHAT_APPS = frozenset(
    {"telegram", "telegram desktop", "slack", "whatsapp", "discord", "mail", "microsoft teams", "signal", "messenger"}
)


# The request names the guide's subject outright (not just "a message").
_NAMED = {
    "screen recording": re.compile(r"record", re.I),
    "Messages": re.compile(r"i\s?message|\bsms\b|\btext\b|messages\s+app", re.I),
    "Telegram": re.compile(r"telegram", re.I),
    "YouTube": re.compile(r"you\s?tube", re.I),
    "copying between apps": re.compile(r"copy|paste|clipboard|terminal|command", re.I),
}


def for_request(app: str | None, request: str, told: set[str]) -> list[str]:
    """The guides that fit: the request is about it (always), or its app is
    in front and this conversation has not had it yet. `told` is updated."""
    front = " ".join(str(app or "").lower().split())
    out = []
    for g in GUIDES:
        asked = bool(g.about.search(request or ""))
        here = front in {a.lower() for a in g.apps}
        if asked and not here and front in CHAT_APPS and not _NAMED[g.name].search(request or ""):
            asked = False  # "send a message to Sam" with Slack in front is about Slack
        if asked or (here and g.name not in told):
            told.add(g.name)
            out.append(g.text)
    return out[:2]
