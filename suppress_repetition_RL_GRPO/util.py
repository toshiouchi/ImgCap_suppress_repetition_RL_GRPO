import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import random
from typing import Sequence, Dict, Tuple, Union

import torch
from torch.utils.data import Dataset
import tiktoken
from torchvision.transforms import v2

'''
データセットを分割するための2つの排反なインデックス集合を生成する関数
dataset    : 分割対称のデータセット
ratio      : 1つ目のセットに含めるデータ量の割合
random_seed: 分割結果を不変にするためのシード
'''
def generate_subset(dataset: Dataset, ratio: float,
                    random_seed: int=0):
    # サブセットの大きさを計算
    size = int(len(dataset) * ratio)

    indices = list(range(len(dataset)))

    # 二つのセットに分ける前にシャッフル
    #random.seed(random_seed)
    #random.shuffle(indices)

    # セット1とセット2のサンプルのインデックスに分割
    indices1, indices2 = indices[:size], indices[size:]

    return indices1, indices2
    
def generate_subset_test_val_train(dataset: Dataset, test_ratio: float,
                    val_ratio: float, random_seed: int=0):
    # サブセットの大きさを計算
    size_test = int(len(dataset) * test_ratio)
    size_val = int(len(dataset) * val_ratio )
    #size_train = len(dataset ) - size_test - size_val

    indices = list(range(len(dataset)))

    # 二つのセットに分ける前にシャッフル
    #random.seed(random_seed)
    #random.shuffle(indices)

    # セット1とセット2のサンプルのインデックスに分割
    indices_test, indices_val, indices_train = indices[:size_test], indices[size_test:size_test+size_val], indices[size_test+size_val:]

    return indices_test, indices_val, indices_train    
    
'''
サンプルからミニバッチを生成するcollate関数
batch     : CocoCaptionsからサンプルした複数の画像とラベルをまとめたもの
word_to_id: 単語->単語ID辞書
'''
def collate_func(batch: Sequence[Tuple[Union[torch.Tensor, str]]],
                 tokenizer, eos_token_id,
                 pad_token_id, length_max ):
    imgs, captions1 = zip(*batch)

    # それぞれのサンプルの5個のキャプションの中から1つを選択してトークナイズ
    #captions = [tokenize_caption(
    #    random.choice(cap), word_to_id) for cap in captions]
    captions = []
    for cap in captions1:
        caption = tokenizer.encode( random.choice( cap ) )
        caption.append( eos_token_id )
        caption.append( eos_token_id )
        captions.append( caption )

    # キャプションの長さが降順になるように並び替え
    #batch = zip(imgs, captions)
    #batch = sorted(batch, key=lambda x: len(x[1]), reverse=True)
    #imgs, captions = zip(*batch)
    imgs = torch.stack(imgs)

    lengths = [ len( cap ) for cap in captions]
    targets = torch.full((len(captions), length_max),
                         pad_token_id, dtype=torch.int64)
    for i, cap in enumerate(captions):
        end = lengths[i]
        targets[i, :end] = torch.tensor( cap[:end] )
    
    return imgs, targets, lengths

'''
サンプルからミニバッチを生成するcollate関数
batch     : CocoCaptionsからサンプルした複数の画像とラベルをまとめたもの
word_to_id: 単語->単語ID辞書
'''
# 画像のtransformsを定義
transforms = v2.Compose([
    v2.Resize((336, 336)),
    v2.AutoAugment(),
    #v2.ToTensor(),
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    ## Coco データセット 2017 train の平均と標準偏差
    #v2.Normalize((0.456,0.427,0.401),(0.224,0.219,0.231) )
    # ImageNetデータセットの平均と標準偏差
    #v2.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    # Clip Model の config から引用。
    v2.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
])

transforms2 = v2.Compose([
    v2.Resize((224, 224)),
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    #v2.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
])

# 画像のtransformsを定義
transforms3 = v2.Compose([
    v2.Resize((336, 336)),
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    ## Coco データセット 2017 train の平均と標準偏差
    #v2.Normalize((0.456,0.427,0.401),(0.224,0.219,0.231) )
    # ImageNetデータセットの平均と標準偏差
    #v2.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    # Clip Model の config から引用。
    v2.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
])


def collate_func5(batch: Sequence[Tuple[Union[torch.Tensor, str]]],
                 tokenizer, eos_token_id, pad_token_id, length_max):
    imgs, captions1 = zip(*batch)
    
    imgs1 = []
    imgs2 = []
    captions = []
    for (cap, img ) in zip( captions1, imgs ) :
        imgs1.append( transforms(img) )
        imgs2.append( transforms2(img) )   
        caption = tokenizer.encode(random.choice(cap))
        #caption = tokenizer.encode(cap[0])
        caption.append( eos_token_id )
        caption.append( eos_token_id )
        captions.append( caption )


    #captions = []
    #for cap in captions1:
    #    caption = tokenizer.encode(random.choice(cap))
    #    print( "DEBUG: 2 caption:", caption )
    #    caption.append( eos_token_id )
    #    caption.append( eos_token_id )
    #    captions.append( caption )


    # それぞれのサンプルの5個のキャプションの中から1つを選択してトークナイズ
    #captions = [tokenize_caption(
    #    random.choice(cap), word_to_id) for cap in captions]
    #captions = [tokenizer.encode(random.choice(cap)) for cap in captions ] 
    #captions.append( eos_token_id )
    #captions.append( eos_token_id )


    # キャプションの長さが降順になるように並び替え
    #batch = zip(imgs, captions)
    #batch = sorted(batch, key=lambda x: len(x[1]), reverse=True)
    #imgs, captions = zip(*batch)
    imgs1 = torch.stack(imgs1)
    imgs2 = torch.stack(imgs2)

    #print( "DEBUG: 1 captions:", captions )
    lengths = [ len( cap ) for cap in captions]
    targets = torch.full((len(captions), length_max),
                         pad_token_id, dtype=torch.int64)
    for i, cap in enumerate(captions):
        end = lengths[i]
        targets[i, :end] = torch.tensor( cap[:end] )
    
    return imgs1, imgs2, targets, lengths

def collate_func6(batch: Sequence[Tuple[Union[torch.Tensor, str]]],
                 tokenizer, eos_token_id, pad_token_id, length_max):
    imgs, captions1 = zip(*batch)
    
    imgs1 = []
    imgs2 = []
    captions = []
    for (cap, img ) in zip( captions1, imgs ) :
        imgs1.append( transforms3(img) )
        imgs2.append( transforms2(img) )   
        #caption = tokenizer.encode(random.choice(cap))
        caption = tokenizer.encode(cap[0])
        caption.append( eos_token_id )
        caption.append( eos_token_id )
        captions.append( caption )


    #captions = []
    #for cap in captions1:
    #    caption = tokenizer.encode(random.choice(cap))
    #    print( "DEBUG: 2 caption:", caption )
    #    caption.append( eos_token_id )
    #    caption.append( eos_token_id )
    #    captions.append( caption )


    # それぞれのサンプルの5個のキャプションの中から1つを選択してトークナイズ
    #captions = [tokenize_caption(
    #    random.choice(cap), word_to_id) for cap in captions]
    #captions = [tokenizer.encode(random.choice(cap)) for cap in captions ] 
    #captions.append( eos_token_id )
    #captions.append( eos_token_id )


    # キャプションの長さが降順になるように並び替え
    #batch = zip(imgs, captions)
    #batch = sorted(batch, key=lambda x: len(x[1]), reverse=True)
    #imgs, captions = zip(*batch)
    imgs1 = torch.stack(imgs1)
    imgs2 = torch.stack(imgs2)

    #print( "DEBUG: 1 captions:", captions )
    lengths = [ len( cap ) for cap in captions]
    targets = torch.full((len(captions), length_max),
                         pad_token_id, dtype=torch.int64)
    for i, cap in enumerate(captions):
        end = lengths[i]
        targets[i, :end] = torch.tensor( cap[:end] )
    
    return imgs1, imgs2, targets, lengths



def collate_func7(batch: Sequence[Tuple[Union[torch.Tensor, str]]],
                 tokenizer, eos_token_id, pad_token_id, length_max):
    imgs, captions1 = zip(*batch)

    #print( "1" )
    imgs1 = []
    imgs2 = []
    captions2 = []
    for (cap, img ) in zip( captions1, imgs ) :
        imgs1.append( transforms3(img) )
        imgs2.append( transforms2(img) )   
        #caption = tokenizer.encode(random.choice(cap))
        #captions0 = [ tokenizer.encode(ca) for ca in cap ]
        ## バッチでエンコード（PyTorchテンソルで出力）
        encoded = tokenizer(
           cap,
           padding=False,          # バッチ内の最大長に合わせてパディング
           truncation=True,       # モデルの最大長（512など）を超えたら切り捨て
           max_length=length_max,        # 必要に応じて最大長を指定
           #return_tensors="pt"    # 'pt' で PyTorch の Tensor として返す
        )
        captions0 = encoded["input_ids"]
        #print( "captions0:", captions0 )
        captions = []
        for caption in captions0:
            caption.append( eos_token_id )
            caption.append( eos_token_id )
            captions.append( caption )
        captions2.append( captions )

    #print( "2" )

    # キャプションの長さが降順になるように並び替え
    imgs1 = torch.stack(imgs1)
    imgs2 = torch.stack(imgs2)

    captions3 = captions2
    #captions2 = captions2.transpose( 0, 1 )
    captions2 = [list(x) for x in zip(*captions3)]

    #print( "3" )
    targets2 = torch.zeros( 5, len(captions2[0]), length_max, dtype=torch.int )
    #targets2 = []
    lengths2 = []
    for j, captions in enumerate( captions2 ):
    	lengths = [ len( cap ) for cap in captions]
    	lengths2.append( lengths )
    	targets = torch.full((len(captions), length_max),
                         pad_token_id, dtype=torch.int64)
    	for i, cap in enumerate(captions):
            end = lengths[i]
            targets[i, :end] = torch.tensor( cap[:end] )
    	targets2[j] = targets
    
    lengths2 = torch.tensor( lengths2 )
    lengths2 = lengths2.transpose( 0, 1 )
    targets2 = targets2.transpose( 0, 1 )

    #print( "4" )
    
    return imgs1, imgs2, targets2, lengths2



def collate_func_bert(batch: Sequence[Tuple[Union[torch.Tensor, str]]],
                 tokenizer):
    imgs, captions = zip(*batch)

    # それぞれのサンプルの5個のキャプションの中から1つを選択してトークナイズ
    captions = [tokenize_caption_bert(
        random.choice(cap), tokenizer) for cap in captions]

    # キャプションの長さが降順になるように並び替え
    batch = zip(imgs, captions)
    batch = sorted(batch, key=lambda x: len(x[1]), reverse=True)
    imgs, captions = zip(*batch)
    imgs = torch.stack(imgs)

    #print( "len captions:", len(captions) )
    lengths = [cap.shape[0] for cap in captions]
    #print( "captions:", captions )
    #print( "lengths:", lengths )
    #lengths = [ 58 for cap in captions]
    #targets = torch.full((len(captions), max(lengths)),
    targets = torch.full((len(captions), 58),
                         #word_to_id['<null>'], dtype=torch.int64)
                         #word_to_id['<pad>'], dtype=torch.int64)
                         tokenizer.pad_token_id, dtype=torch.int64)
                         #50256, dtype=torch.int64)
    for i, cap in enumerate(captions):
        end = lengths[i]
        if end >= 58:
            end = 58
        targets[i, :end] = cap[:end]
    
    return imgs, targets, lengths
    
def collate_func4(batch: Sequence[Tuple[Union[torch.Tensor, str]]],
                 word_to_id: Dict[str, int]):
    imgs, captions = zip(*batch)

    # それぞれのサンプルの5個のキャプションの中から1つを選択してトークナイズ
    captions = [tokenize_caption(
        random.choice(cap), word_to_id) for cap in captions]

    # キャプションの長さが降順になるように並び替え
    batch = zip(imgs, captions)
    batch = sorted(batch, key=lambda x: len(x[1]), reverse=True)
    imgs, captions = zip(*batch)
    
    result_size = max( imgs[0].shape[1], imgs[0].shape[2] )
    max_height = result_size
    max_width = result_size
    for img in imgs:
        height, width = img.shape[1:]
        max_height = max(max_height, height)
        max_width = max(max_width, width)

    imgs = batch[0][0].new_zeros(
        (len(batch), 3, max_height, max_width))
    # 真偽値を保持するマスクのテンソルは真の値で初期化
    masks = batch[0][0].new_ones(
        (len(batch), max_height, max_width), dtype=torch.bool)
    targets = []
    for i, (img, caption) in enumerate(batch):
        height, width = img.shape[1:]
        imgs[i, :, :height, :width] = img
        # 画像領域には偽の値を設定
        masks[i, :height, :width] = False

        #captionss.append(caption)    
    
    #imgs = torch.stack(imgs)

    lengths = [cap.shape[0] for cap in captions]
    targets = torch.full((len(captions), max(lengths)),
                         word_to_id['<null>'], dtype=torch.int64)
    for i, cap in enumerate(captions):
        end = lengths[i]
        targets[i, :end] = cap[:end]
    
    return imgs, masks, targets, lengths

'''
サンプルからミニバッチを生成するcollate関数
batch     : CocoCaptionsからサンプルした複数の画像とラベルをまとめたもの
word_to_id: 単語->単語ID辞書
'''
def collate_func3(batch: Sequence[Tuple[Union[torch.Tensor, str]]],
                 word_to_id: Dict[str, int]):
    imgs, captions = zip(*batch)

    # それぞれのサンプルの5個のキャプションの中から1つを選択してトークナイズ
    captions = [tokenize_caption(
        random.choice(cap), word_to_id) for cap in captions]

    # キャプションの長さが降順になるように並び替え
    batch = zip(imgs, captions)
    batch = sorted(batch, key=lambda x: len(x[1]), reverse=True)
    imgs, captions = zip(*batch)
    
    max_height = 0
    max_width = 0
    for img, _ in batch:
        height, width = img.shape[1:]
        max_height = max(max_height, height)
        max_width = max(max_width, width)
        
    const =  max( max_height, max_width )

    imgs2 = batch[0][0].new_zeros( (len(batch), 3, const, const ))
    masks = batch[0][0].new_ones( ( len(batch), const, const ), dtype=torch.bool )
    
    for i, img in enumerate( imgs ):
    	height, width = img.shape[1:]
    	#print( "height:", height )
    	#print( "width:", width )
    	imgs2[i, :, :height, :width ] = img
    	masks[i, :height, :width] = False
    #imgs2 = torch.stack(imgs2)
    imgs2 = torch.Tensor( imgs2 )

    lengths = [cap.shape[0] for cap in captions]
    targets = torch.full((len(captions), max(lengths)),
                         word_to_id['<null>'], dtype=torch.int64)
    for i, cap in enumerate(captions):
        end = lengths[i]
        targets[i, :end] = cap[:end]
    
    return imgs2, targets, lengths, masks
    
def collate_func2(batch: Sequence[Tuple[Union[torch.Tensor, str]]],
                 word_to_id: Dict[str, int]):
    imgs, captions = zip(*batch)

    # それぞれのサンプルの5個のキャプションの中から1つを選択してトークナイズ
    captions = [tokenize_caption2(
        random.choice(cap), word_to_id) for cap in captions]

    # キャプションの長さが降順になるように並び替え
    batch = zip(imgs, captions)
    batch = sorted(batch, key=lambda x: len(x[1]), reverse=True)
    imgs, captions = zip(*batch)
    imgs = torch.stack(imgs)

    lengths = [cap.shape[0] for cap in captions]
    targets = torch.full((len(captions), max(lengths)),
                         word_to_id['<null>'], dtype=torch.int64)
    for i, cap in enumerate(captions):
        end = lengths[i]
        targets[i, :end] = cap[:end]
    
    return imgs, targets, lengths


'''
トークナイザ - 文章(caption)を単語IDのリスト(tokens_id)に変換
caption   : 画像キャプション
word_to_id: 単語->単語ID辞書
'''
def tokenize_caption(caption: str, word_to_id: Dict[str, int]):
    tokens = caption.lower().split()
    
    tokens_temp = []    
    # 単語についたピリオド、カンマを削除
    for token in tokens:
        if token == '.' or token == ',':
            continue

        token = token.rstrip('.')
        token = token.rstrip(',')
        
        tokens_temp.append(token)
    
    tokens = tokens_temp        
        
    # 文章(caption)を単語IDのリスト(tokens_id)に変換
    tokens_ext = ['<start>'] + tokens + ['<end>']
    tokens_id = []
    for k in tokens_ext:
        if k in word_to_id:
            #if word_to_id[k] == 0:
            #    print( "token_id is 0 " )
            #if k == '<start>':
            #    print( "word_to_id['<start>']:", word_to_id['<start>'] )
            #if k == '<end>':
            #    print( "word_to_id['<end>']:", word_to_id['<end>'] )
            tokens_id.append(word_to_id[k])
        else:
            #print( "<unk>" )
            #print( "word_to_id['<unk>']", word_to_id['<unk>'] )
            tokens_id.append(word_to_id['<unk>'])
    
    return torch.Tensor(tokens_id)
    
def tokenize_caption_bert(caption: str, tokenizer):
    #tokens = caption.lower().split()
    
    #tokens_temp = []    
    ## 単語についたピリオド、カンマを削除
    #for token in tokens:
    #    if token == '.' or token == ',':
    #        continue

    #    token = token.rstrip('.')
    #    token = token.rstrip(',')
        
    #    tokens_temp.append(token)
    
    #tokens = tokens_temp        
        
    # 文章(caption)を単語IDのリスト(tokens_id)に変換
    #tokens_ext = ['<start>'] + tokens + ['<end>']
    #tokens_ext = ['<start>'] + tokens + ['<end>']
    tokens_id = tokenizer(caption, return_tensors = 'pt').input_ids[0]
    #print( "tokens_id:", tokens_id )
    #tokens_id = []
    #for k in tokens_ext:
    #    if k in word_to_id:
    #        #if word_to_id[k] == 0:
    #        #    print( "token_id is 0 " )
    #        #if k == '<start>':
    #        #    print( "word_to_id['<start>']:", word_to_id['<start>'] )
    #        #if k == '<end>':
    #        #    print( "word_to_id['<end>']:", word_to_id['<end>'] )
    #        tokens_id.append(word_to_id[k])
    #    else:
    #        #print( "<unk>" )
    #        #print( "word_to_id['<unk>']", word_to_id['<unk>'] )
    #        tokens_id.append(word_to_id['<unk>'])
    
    return tokens_id
    
def tokenize_caption2(caption: str, word_to_id: Dict[str, int]):
    tokens = caption.lower().split()
    
    tokens_temp = []    
    # 単語についたピリオド、カンマを削除
    for token in tokens:
        if token == '.' or token == ',':
            continue

        token = token.rstrip('.')
        token = token.rstrip(',')
        
        tokens_temp.append(token)
    
    tokens = tokens_temp        
        
    # 文章(caption)を単語IDのリスト(tokens_id)に変換
    #tokens_ext = ['<start>'] + tokens + ['<end>']
    tokens_ext = tokens
    tokens_id = []
    for k in tokens_ext:
        if k in word_to_id:
            tokens_id.append(word_to_id[k])
        else:
            tokens_id.append(word_to_id['<unk>'])
    
    return torch.Tensor(tokens_id)
