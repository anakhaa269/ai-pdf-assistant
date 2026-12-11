
// ==========================================
// CONFIGURATION
// ==========================================

const API_BASE_URL = "";


// ==========================================
// HTML ELEMENTS
// ==========================================

const pdfInput = document.getElementById("pdfInput");
const documentList = document.getElementById("documentList");
const documentCount = document.getElementById("documentCount");

const selectedDocument = document.getElementById("selectedDocument");
const pageTitle = document.getElementById("pageTitle");

const welcomeScreen = document.getElementById("welcomeScreen");
const chatMessages = document.getElementById("chatMessages");

const questionInput = document.getElementById("questionInput");
const sendBtn = document.getElementById("sendBtn");

const newChatBtn = document.getElementById("newChatBtn");


// ==========================================
// SESSION CONFIGURATION
// ==========================================

const FETCH_OPTIONS = {
    credentials: "same-origin"
};


// ==========================================
// CHAT HISTORY UI
// ==========================================

const chatHistorySection = document.createElement("div");

chatHistorySection.className = "chat-history-section";

const chatHistoryHeading = document.createElement("h3");

chatHistoryHeading.textContent = "Chat History";

const chatHistoryList = document.createElement("div");

chatHistoryList.id = "chatHistoryList";
chatHistoryList.className = "chat-history-list";

chatHistorySection.appendChild(chatHistoryHeading);
chatHistorySection.appendChild(chatHistoryList);

newChatBtn.insertAdjacentElement(
    "afterend",
    chatHistorySection
);


const historyStyle = document.createElement("style");

historyStyle.textContent = `
.chat-history-section {
    margin-top: 20px;
}

.chat-history-section h3 {
    font-size: 15px;
    margin-bottom: 10px;
}

.chat-history-list {
    display: flex;
    flex-direction: column;
    gap: 8px;
}

.chat-history-item {
    padding: 10px;
    border-radius: 8px;
    cursor: pointer;
    font-size: 13px;
    overflow: hidden;
    text-overflow: ellipsis;
    text-align: left;
    background: transparent;
    border: none;
    color: inherit;
    width: 100%;
}

.chat-history-item:hover {
    background: rgba(128, 128, 128, 0.15);
}

.chat-history-item.active {
    background: rgba(128, 128, 128, 0.22);
}

.chat-history-empty {
    font-size: 12px;
    opacity: 0.65;
    padding: 8px;
}

.chat-history-date {
    display: block;
    font-size: 11px;
    opacity: 0.65;
    margin-top: 4px;
}
`;

document.head.appendChild(historyStyle);


// ==========================================
// APPLICATION DATA
// ==========================================

let documents = [];

let selectedDocumentId = null;

let currentChatId = null;

let isProcessing = false;


// ==========================================
// INITIALIZE ANONYMOUS SESSION
// ==========================================

async function initializeSession() {

    const response = await fetch(
        `${API_BASE_URL}/api/session`,
        {
            ...FETCH_OPTIONS,
            method: "GET"
        }
    );

    if (!response.ok) {
        throw new Error("Could not initialize your workspace.");
    }

    const result = await response.json();

    console.log("Anonymous workspace initialized.");

    return result;
}


// ==========================================
// LOAD DOCUMENTS
// ==========================================

async function loadDocuments() {

    try {

        const response = await fetch(
            `${API_BASE_URL}/api/documents`,
            FETCH_OPTIONS
        );

        if (!response.ok) {
            throw new Error("Could not load documents.");
        }

        const data = await response.json();

        documents = Array.isArray(data.documents)
            ? data.documents
            : [];

        if (
            selectedDocumentId &&
            !documents.some(
                doc => doc.document_id === selectedDocumentId
            )
        ) {

            selectedDocumentId = null;
            currentChatId = null;

        }

        if (selectedDocumentId) {
            updateSelectedDocument();
        }

        displayDocuments();

        await loadChatHistory();

    } catch (error) {

        console.error("Document loading error:", error);

        documentList.textContent =
            "Unable to load documents.";

    }

}


// ==========================================
// DISPLAY DOCUMENTS
// ==========================================

function displayDocuments() {

    documentList.innerHTML = "";

    documentCount.textContent = documents.length;

    if (documents.length === 0) {

        const emptyMessage = document.createElement("p");

        emptyMessage.className = "empty-documents";

        emptyMessage.textContent =
            "No documents uploaded yet.";

        documentList.appendChild(emptyMessage);

        return;
    }

    documents.forEach(doc => {

        const item = document.createElement("div");

        item.className = "document-item";

        if (doc.document_id === selectedDocumentId) {
            item.classList.add("active");
        }

        item.textContent = "📄 " + doc.filename;

        item.title = doc.filename;

        item.addEventListener("click", function () {

            selectDocument(doc);

        });

        documentList.appendChild(item);

    });

}


// ==========================================
// SELECT DOCUMENT
// ==========================================

function selectDocument(doc) {

    selectedDocumentId = doc.document_id;

    currentChatId = null;

    updateSelectedDocument();

    chatMessages.innerHTML = "";

    welcomeScreen.style.display = "block";

    questionInput.disabled = false;

    displayDocuments();

    loadChatHistory();

    updateSendButton();

}


// ==========================================
// UPDATE SELECTED DOCUMENT
// ==========================================

function updateSelectedDocument() {

    const doc = documents.find(
        item => item.document_id === selectedDocumentId
    );

    if (!doc) {
        return;
    }

    selectedDocument.textContent = doc.filename;

    pageTitle.textContent = "Chat with your PDF";

}


// ==========================================
// UPLOAD MULTIPLE PDF FILES
// ==========================================

pdfInput.addEventListener("change", async function () {

    const files = Array.from(pdfInput.files);

    if (files.length === 0) {
        return;
    }

    let uploadedCount = 0;

    for (const file of files) {

        if (
            file.type !== "application/pdf" &&
            !file.name.toLowerCase().endsWith(".pdf")
        ) {

            alert(file.name + " is not a PDF file.");

            continue;

        }

        try {

            const formData = new FormData();

            formData.append("file", file);

            const response = await fetch(
                `${API_BASE_URL}/api/upload`,
                {
                    ...FETCH_OPTIONS,
                    method: "POST",
                    body: formData
                }
            );

            const result = await response.json();

            if (!response.ok) {

                throw new Error(
                    result.detail || "Upload failed."
                );

            }

            uploadedCount++;

            console.log("Uploaded successfully:", result);

            if (result.document_id) {

                selectedDocumentId = result.document_id;

                currentChatId = null;

            }

        } catch (error) {

            console.error("Upload error:", error);

            alert(
                "Failed to upload " +
                file.name +
                ": " +
                error.message
            );

        }

    }

    await loadDocuments();

    if (selectedDocumentId) {

        chatMessages.innerHTML = "";

        welcomeScreen.style.display = "block";

        updateSelectedDocument();

        questionInput.disabled = false;

        updateSendButton();

    }

    if (uploadedCount > 0) {

        alert(
            uploadedCount +
            " PDF file(s) uploaded successfully."
        );

    }

    pdfInput.value = "";

});


// ==========================================
// LOAD SAVED CHAT HISTORY
// ==========================================

async function loadChatHistory() {

    try {

        let url = `${API_BASE_URL}/api/chats`;

        if (selectedDocumentId) {

            url +=
                `?document_id=${encodeURIComponent(selectedDocumentId)}`;

        }

        const response = await fetch(
            url,
            FETCH_OPTIONS
        );

        if (!response.ok) {

            throw new Error("Could not load chat history.");

        }

        const data = await response.json();

        displayChatHistory(data.chats || []);

    } catch (error) {

        console.error("Chat history error:", error);

        chatHistoryList.textContent =
            "Unable to load chat history.";

    }

}


// ==========================================
// DISPLAY SAVED CHATS
// ==========================================

function displayChatHistory(chats) {

    chatHistoryList.innerHTML = "";

    if (chats.length === 0) {

        const emptyMessage = document.createElement("p");

        emptyMessage.className = "chat-history-empty";

        emptyMessage.textContent =
            "No previous conversations.";

        chatHistoryList.appendChild(emptyMessage);

        return;

    }

    chats.forEach(chat => {

        const item = document.createElement("button");

        item.type = "button";

        item.className = "chat-history-item";

        if (chat.chat_id === currentChatId) {
            item.classList.add("active");
        }

        const title = document.createElement("span");

        title.textContent = chat.title || "New conversation";

        const date = document.createElement("span");

        date.className = "chat-history-date";

        date.textContent = chat.updated_at
            ? new Date(
                chat.updated_at.replace(" ", "T") + "Z"
            ).toLocaleString()
            : "";

        item.appendChild(title);
        item.appendChild(date);

        item.addEventListener("click", function () {

            openChat(chat.chat_id);

        });

        chatHistoryList.appendChild(item);

    });

}


// ==========================================
// OPEN AN OLD CONVERSATION
// ==========================================

async function openChat(chatId) {

    if (isProcessing) {
        return;
    }

    try {

        const response = await fetch(
            `${API_BASE_URL}/api/chats/${encodeURIComponent(chatId)}`,
            FETCH_OPTIONS
        );

        const result = await response.json();

        if (!response.ok) {

            throw new Error(
                result.detail || "Could not open conversation."
            );

        }

        const chat = result.chat;

        currentChatId = chatId;

        selectedDocumentId = chat.document_id;

        const matchingDocument = documents.find(
            doc => doc.document_id === chat.document_id
        );

        if (matchingDocument) {

            updateSelectedDocument();

            questionInput.disabled = false;

        } else {

            selectedDocument.textContent =
                "PDF not currently loaded";

            pageTitle.textContent =
                "Previous Conversation";

            questionInput.disabled = true;

        }

        chatMessages.innerHTML = "";

        welcomeScreen.style.display = "none";

        (result.messages || []).forEach(message => {

            const type = message.role === "user"
                ? "user-message"
                : "ai-message";

            addMessage(
                message.content,
                type
            );

        });

        displayDocuments();

        await loadChatHistory();

        updateSendButton();

        console.log("Conversation opened:", result);

    } catch (error) {

        console.error("Open chat error:", error);

        alert(error.message);

    }

}


// ==========================================
// DISPLAY CHAT MESSAGE
// ==========================================

function addMessage(message, type, sourcePages = []) {

    const messageElement = document.createElement("div");

    messageElement.className = "message " + type;

    messageElement.textContent = message;

    if (
        type === "ai-message" &&
        sourcePages.length > 0
    ) {

        const sourceElement = document.createElement("div");

        sourceElement.className = "source-info";

        sourceElement.textContent =
            "Source pages: " +
            [...new Set(sourcePages)].join(", ");

        messageElement.appendChild(sourceElement);

    }

    chatMessages.appendChild(messageElement);

    messageElement.scrollIntoView({
        behavior: "smooth",
        block: "end"
    });

}


// ==========================================
// ASK QUESTION
// ==========================================

async function askQuestion() {

    const question = questionInput.value.trim();

    if (!question || isProcessing) {
        return;
    }

    if (!selectedDocumentId) {

        alert("Please select a PDF document first.");

        return;

    }

    addMessage(question, "user-message");

    questionInput.value = "";

    welcomeScreen.style.display = "none";

    isProcessing = true;

    updateSendButton();

    const loadingMessage = document.createElement("div");

    loadingMessage.className = "message ai-message";

    loadingMessage.textContent = "Thinking...";

    chatMessages.appendChild(loadingMessage);

    try {

        const response = await fetch(
            `${API_BASE_URL}/api/ask`,
            {
                ...FETCH_OPTIONS,
                method: "POST",

                headers: {
                    "Content-Type": "application/json"
                },

                body: JSON.stringify({

                    document_id: selectedDocumentId,

                    question: question,

                    chat_id: currentChatId

                })

            }
        );

        const result = await response.json();

        if (!response.ok) {

            throw new Error(
                result.detail || "Failed to get an answer."
            );

        }

        loadingMessage.remove();

        currentChatId = result.chat_id;

        addMessage(
            result.answer,
            "ai-message",
            result.source_pages || []
        );

        await loadChatHistory();

        console.log("AI response:", result);

    } catch (error) {

        loadingMessage.remove();

        addMessage(
            "Sorry, something went wrong: " + error.message,
            "ai-message"
        );

        console.error("Question error:", error);

    } finally {

        isProcessing = false;

        updateSendButton();

        questionInput.focus();

    }

}


// ==========================================
// SEND BUTTON
// ==========================================

sendBtn.addEventListener("click", askQuestion);


// ==========================================
// ENTER KEY TO SEND MESSAGE
// ==========================================

questionInput.addEventListener("keydown", function (event) {

    if (
        event.key === "Enter" &&
        !event.shiftKey
    ) {

        event.preventDefault();

        askQuestion();

    }

});


// ==========================================
// ENABLE / DISABLE SEND BUTTON
// ==========================================

function updateSendButton() {

    sendBtn.disabled =
        !selectedDocumentId ||
        !questionInput.value.trim() ||
        isProcessing;

}

questionInput.addEventListener(
    "input",
    updateSendButton
);


// ==========================================
// NEW CHAT BUTTON
// ==========================================

newChatBtn.addEventListener("click", function () {

    if (isProcessing) {
        return;
    }

    currentChatId = null;

    chatMessages.innerHTML = "";

    welcomeScreen.style.display = "block";

    questionInput.value = "";

    if (selectedDocumentId) {

        questionInput.disabled = false;

    }

    loadChatHistory();

    updateSendButton();

});


// ==========================================
// INITIALIZE APPLICATION
// ==========================================

async function initializeApp() {

    questionInput.disabled = true;

    sendBtn.disabled = true;

    try {

        // Initialize the browser's private workspace first.
        await initializeSession();

        // Load only documents belonging to this workspace.
        await loadDocuments();

        console.log("AI PDF Assistant initialized.");

    } catch (error) {

        console.error("Application initialization error:", error);

        documentList.textContent =
            "Unable to initialize your workspace. Please refresh.";

    }

}

initializeApp();
