import logging
from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes
from inference_sdk import InferenceHTTPClient
import bot_config
import os
import cv2
import tempfile

# Enable logging
logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    level=logging.INFO
)
logger = logging.getLogger(__name__)

# Initialize Roboflow Client with correct API URL
print("Connecting to Roboflow...")
CLIENT = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key=bot_config.ROBOFLOW_API_KEY
)
print("Roboflow client ready!")


def draw_boxes(image_path, predictions):
    """Draw detection boxes on image"""
    img = cv2.imread(image_path)

    for pred in predictions:
        x = int(pred['x'] - pred['width'] / 2)
        y = int(pred['y'] - pred['height'] / 2)
        w = int(pred['width'])
        h = int(pred['height'])

        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 3)

        label = f"{pred['class']} {pred['confidence']:.2f}"
        cv2.putText(img, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    result_path = image_path.replace('.jpg', '_result.jpg')
    cv2.imwrite(result_path, img)
    return result_path


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "🦪 Oyster Counter Bot\n\n"
        "Send me a photo and I'll count the oysters!"
    )


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Just send me a photo of oysters!\n"
        "I'll count them and show you the results."
    )


async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    try:
        await update.message.reply_text("📥 Got it! Analyzing...")

        photo = update.message.photo[-1]
        file = await context.bot.get_file(photo.file_id)

        temp_dir = tempfile.gettempdir()
        image_path = os.path.join(temp_dir, f"{photo.file_id}.jpg")

        await file.download_to_drive(image_path)

        await update.message.reply_text("🔍 Counting oysters...")

        # Run workflow with correct parameters
        result = CLIENT.run_workflow(
            workspace_name=bot_config.ROBOFLOW_WORKSPACE,
            workflow_id=bot_config.ROBOFLOW_WORKFLOW_ID,
            images={"image": image_path},
            use_cache=True
        )

        print("Workflow result:", result)

        # Parse predictions from workflow output
        predictions = []
        count = 0

        if result and len(result) > 0:
            output = result[0]

            # Look for predictions in various possible locations
            if isinstance(output, dict):
                # Check common output keys
                for key in ['predictions', 'detections', 'results']:
                    if key in output:
                        if isinstance(output[key], list):
                            predictions = output[key]
                            count = len(predictions)
                            break
                        elif isinstance(output[key], dict) and 'predictions' in output[key]:
                            predictions = output[key]['predictions']
                            count = len(predictions)
                            break

                # If still no predictions, check nested structures
                if count == 0:
                    for value in output.values():
                        if isinstance(value, dict) and 'predictions' in value:
                            predictions = value['predictions']
                            count = len(predictions)
                            break

        if count == 0:
            await update.message.reply_text(
                "⚠️ No oysters detected.\n"
                "Try a clearer photo with better lighting!"
            )
            os.remove(image_path)
            return

        # Draw boxes
        result_path = draw_boxes(image_path, predictions)

        # Send results
        await update.message.reply_text(f"✅ Found {count} oyster(s)!")

        with open(result_path, 'rb') as img:
            await update.message.reply_photo(
                photo=img,
                caption=f"🦪 Oysters detected: {count}"
            )

        # Cleanup
        os.remove(image_path)
        os.remove(result_path)

    except Exception as e:
        logger.error(f"Error: {e}")
        await update.message.reply_text(f"❌ Error: {str(e)}")
        if os.path.exists(image_path):
            os.remove(image_path)


def main():
    print("Starting bot...")

    application = Application.builder().token(bot_config.TELEGRAM_BOT_TOKEN).build()

    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("help", help_command))
    application.add_handler(MessageHandler(filters.PHOTO, handle_photo))

    print("✅ Bot running!")
    application.run_polling(allowed_updates=Update.ALL_TYPES, drop_pending_updates=True)


if __name__ == '__main__':
    main()
