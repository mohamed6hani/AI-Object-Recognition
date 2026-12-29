const $ = selector => document.querySelector(selector);
let found = null;
let asked = 0;

async function look(file) {
    if (!file) return;
    const mine = ++asked;
    $("#status").textContent = "Looking...";
    let answer;
    try {
        const reply = await fetch("/objects", { method: "POST", body: file });
        answer = await reply.json().catch(() => ({}));
        if (!reply.ok) throw new Error(answer.error || "Something went wrong.");
    } catch (problem) {
        if (mine === asked) $("#status").textContent = problem instanceof TypeError ? "The app did not answer. Is it running?" : problem.message;
        return;
    }
    if (mine !== asked) return; // a newer picture was chosen meanwhile
    $("#picture img").src = answer.preview;
    $("#status").textContent = "";
    found = answer;
    $("main").hidden = false;
    show();
}

function show() {
    const sure = Number($("#sure").value) / 100;
    $("#percent").textContent = $("#sure").value;
    if (!found) return;
    const things = found.objects.filter(thing => thing.score >= sure);
    document.querySelectorAll(".box").forEach(box => box.remove());
    $("#list").replaceChildren();
    for (const thing of [...things].reverse()) { // the most certain on top
        const [left, top, right, bottom] = thing.box;
        const box = document.createElement("div");
        const name = document.createElement("span");
        box.className = "box";
        box.style.borderColor = name.style.background = thing.colour;
        box.style.left = `${left / found.width * 100}%`;
        box.style.top = `${top / found.height * 100}%`;
        box.style.width = `${(right - left) / found.width * 100}%`;
        box.style.height = `${(bottom - top) / found.height * 100}%`;
        name.textContent = `${thing.label} ${Math.round(thing.score * 100)}%`;
        if (top / found.height < 0.07) name.className = "inside";
        box.append(name);
        $("#picture").append(box);
        const line = document.createElement("li");
        line.textContent = name.textContent;
        line.style.borderColor = thing.colour;
        line.onmouseenter = () => box.classList.add("chosen");
        line.onmouseleave = () => box.classList.remove("chosen");
        $("#list").prepend(line);
    }
    $("#count").textContent = things.length ? `${things.length} object${things.length > 1 ? "s" : ""} found.`
        : found.objects.length ? "Nothing this certain. Move the slider to the left to see guesses." : "No known objects found.";
}

$("#file").onchange = event => {
    look(event.target.files[0]);
    event.target.value = ""; // so that the same file can be chosen again
};
$("#sure").oninput = show;
document.ondragover = event => event.preventDefault();
document.ondrop = event => {
    event.preventDefault();
    look(event.dataTransfer.files[0]);
};
