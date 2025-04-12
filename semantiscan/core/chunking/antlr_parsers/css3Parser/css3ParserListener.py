# Generated from /av/data/repos/semantiscan/grammars/css3Parser.g4 by ANTLR 4.13.2
from antlr4 import *
if "." in __name__:
    from .css3Parser import css3Parser
else:
    from css3Parser import css3Parser

# This class defines a complete listener for a parse tree produced by css3Parser.
class css3ParserListener(ParseTreeListener):

    # Enter a parse tree produced by css3Parser#stylesheet.
    def enterStylesheet(self, ctx:css3Parser.StylesheetContext):
        pass

    # Exit a parse tree produced by css3Parser#stylesheet.
    def exitStylesheet(self, ctx:css3Parser.StylesheetContext):
        pass


    # Enter a parse tree produced by css3Parser#goodCharset.
    def enterGoodCharset(self, ctx:css3Parser.GoodCharsetContext):
        pass

    # Exit a parse tree produced by css3Parser#goodCharset.
    def exitGoodCharset(self, ctx:css3Parser.GoodCharsetContext):
        pass


    # Enter a parse tree produced by css3Parser#badCharset.
    def enterBadCharset(self, ctx:css3Parser.BadCharsetContext):
        pass

    # Exit a parse tree produced by css3Parser#badCharset.
    def exitBadCharset(self, ctx:css3Parser.BadCharsetContext):
        pass


    # Enter a parse tree produced by css3Parser#goodImport.
    def enterGoodImport(self, ctx:css3Parser.GoodImportContext):
        pass

    # Exit a parse tree produced by css3Parser#goodImport.
    def exitGoodImport(self, ctx:css3Parser.GoodImportContext):
        pass


    # Enter a parse tree produced by css3Parser#badImport.
    def enterBadImport(self, ctx:css3Parser.BadImportContext):
        pass

    # Exit a parse tree produced by css3Parser#badImport.
    def exitBadImport(self, ctx:css3Parser.BadImportContext):
        pass


    # Enter a parse tree produced by css3Parser#goodNamespace.
    def enterGoodNamespace(self, ctx:css3Parser.GoodNamespaceContext):
        pass

    # Exit a parse tree produced by css3Parser#goodNamespace.
    def exitGoodNamespace(self, ctx:css3Parser.GoodNamespaceContext):
        pass


    # Enter a parse tree produced by css3Parser#badNamespace.
    def enterBadNamespace(self, ctx:css3Parser.BadNamespaceContext):
        pass

    # Exit a parse tree produced by css3Parser#badNamespace.
    def exitBadNamespace(self, ctx:css3Parser.BadNamespaceContext):
        pass


    # Enter a parse tree produced by css3Parser#namespacePrefix.
    def enterNamespacePrefix(self, ctx:css3Parser.NamespacePrefixContext):
        pass

    # Exit a parse tree produced by css3Parser#namespacePrefix.
    def exitNamespacePrefix(self, ctx:css3Parser.NamespacePrefixContext):
        pass


    # Enter a parse tree produced by css3Parser#media.
    def enterMedia(self, ctx:css3Parser.MediaContext):
        pass

    # Exit a parse tree produced by css3Parser#media.
    def exitMedia(self, ctx:css3Parser.MediaContext):
        pass


    # Enter a parse tree produced by css3Parser#mediaQueryList.
    def enterMediaQueryList(self, ctx:css3Parser.MediaQueryListContext):
        pass

    # Exit a parse tree produced by css3Parser#mediaQueryList.
    def exitMediaQueryList(self, ctx:css3Parser.MediaQueryListContext):
        pass


    # Enter a parse tree produced by css3Parser#mediaQuery.
    def enterMediaQuery(self, ctx:css3Parser.MediaQueryContext):
        pass

    # Exit a parse tree produced by css3Parser#mediaQuery.
    def exitMediaQuery(self, ctx:css3Parser.MediaQueryContext):
        pass


    # Enter a parse tree produced by css3Parser#mediaType.
    def enterMediaType(self, ctx:css3Parser.MediaTypeContext):
        pass

    # Exit a parse tree produced by css3Parser#mediaType.
    def exitMediaType(self, ctx:css3Parser.MediaTypeContext):
        pass


    # Enter a parse tree produced by css3Parser#mediaExpression.
    def enterMediaExpression(self, ctx:css3Parser.MediaExpressionContext):
        pass

    # Exit a parse tree produced by css3Parser#mediaExpression.
    def exitMediaExpression(self, ctx:css3Parser.MediaExpressionContext):
        pass


    # Enter a parse tree produced by css3Parser#mediaFeature.
    def enterMediaFeature(self, ctx:css3Parser.MediaFeatureContext):
        pass

    # Exit a parse tree produced by css3Parser#mediaFeature.
    def exitMediaFeature(self, ctx:css3Parser.MediaFeatureContext):
        pass


    # Enter a parse tree produced by css3Parser#page.
    def enterPage(self, ctx:css3Parser.PageContext):
        pass

    # Exit a parse tree produced by css3Parser#page.
    def exitPage(self, ctx:css3Parser.PageContext):
        pass


    # Enter a parse tree produced by css3Parser#pseudoPage.
    def enterPseudoPage(self, ctx:css3Parser.PseudoPageContext):
        pass

    # Exit a parse tree produced by css3Parser#pseudoPage.
    def exitPseudoPage(self, ctx:css3Parser.PseudoPageContext):
        pass


    # Enter a parse tree produced by css3Parser#selectorGroup.
    def enterSelectorGroup(self, ctx:css3Parser.SelectorGroupContext):
        pass

    # Exit a parse tree produced by css3Parser#selectorGroup.
    def exitSelectorGroup(self, ctx:css3Parser.SelectorGroupContext):
        pass


    # Enter a parse tree produced by css3Parser#selector.
    def enterSelector(self, ctx:css3Parser.SelectorContext):
        pass

    # Exit a parse tree produced by css3Parser#selector.
    def exitSelector(self, ctx:css3Parser.SelectorContext):
        pass


    # Enter a parse tree produced by css3Parser#combinator.
    def enterCombinator(self, ctx:css3Parser.CombinatorContext):
        pass

    # Exit a parse tree produced by css3Parser#combinator.
    def exitCombinator(self, ctx:css3Parser.CombinatorContext):
        pass


    # Enter a parse tree produced by css3Parser#simpleSelectorSequence.
    def enterSimpleSelectorSequence(self, ctx:css3Parser.SimpleSelectorSequenceContext):
        pass

    # Exit a parse tree produced by css3Parser#simpleSelectorSequence.
    def exitSimpleSelectorSequence(self, ctx:css3Parser.SimpleSelectorSequenceContext):
        pass


    # Enter a parse tree produced by css3Parser#typeSelector.
    def enterTypeSelector(self, ctx:css3Parser.TypeSelectorContext):
        pass

    # Exit a parse tree produced by css3Parser#typeSelector.
    def exitTypeSelector(self, ctx:css3Parser.TypeSelectorContext):
        pass


    # Enter a parse tree produced by css3Parser#typeNamespacePrefix.
    def enterTypeNamespacePrefix(self, ctx:css3Parser.TypeNamespacePrefixContext):
        pass

    # Exit a parse tree produced by css3Parser#typeNamespacePrefix.
    def exitTypeNamespacePrefix(self, ctx:css3Parser.TypeNamespacePrefixContext):
        pass


    # Enter a parse tree produced by css3Parser#elementName.
    def enterElementName(self, ctx:css3Parser.ElementNameContext):
        pass

    # Exit a parse tree produced by css3Parser#elementName.
    def exitElementName(self, ctx:css3Parser.ElementNameContext):
        pass


    # Enter a parse tree produced by css3Parser#universal.
    def enterUniversal(self, ctx:css3Parser.UniversalContext):
        pass

    # Exit a parse tree produced by css3Parser#universal.
    def exitUniversal(self, ctx:css3Parser.UniversalContext):
        pass


    # Enter a parse tree produced by css3Parser#className.
    def enterClassName(self, ctx:css3Parser.ClassNameContext):
        pass

    # Exit a parse tree produced by css3Parser#className.
    def exitClassName(self, ctx:css3Parser.ClassNameContext):
        pass


    # Enter a parse tree produced by css3Parser#attrib.
    def enterAttrib(self, ctx:css3Parser.AttribContext):
        pass

    # Exit a parse tree produced by css3Parser#attrib.
    def exitAttrib(self, ctx:css3Parser.AttribContext):
        pass


    # Enter a parse tree produced by css3Parser#pseudo.
    def enterPseudo(self, ctx:css3Parser.PseudoContext):
        pass

    # Exit a parse tree produced by css3Parser#pseudo.
    def exitPseudo(self, ctx:css3Parser.PseudoContext):
        pass


    # Enter a parse tree produced by css3Parser#functionalPseudo.
    def enterFunctionalPseudo(self, ctx:css3Parser.FunctionalPseudoContext):
        pass

    # Exit a parse tree produced by css3Parser#functionalPseudo.
    def exitFunctionalPseudo(self, ctx:css3Parser.FunctionalPseudoContext):
        pass


    # Enter a parse tree produced by css3Parser#expression.
    def enterExpression(self, ctx:css3Parser.ExpressionContext):
        pass

    # Exit a parse tree produced by css3Parser#expression.
    def exitExpression(self, ctx:css3Parser.ExpressionContext):
        pass


    # Enter a parse tree produced by css3Parser#negation.
    def enterNegation(self, ctx:css3Parser.NegationContext):
        pass

    # Exit a parse tree produced by css3Parser#negation.
    def exitNegation(self, ctx:css3Parser.NegationContext):
        pass


    # Enter a parse tree produced by css3Parser#negationArg.
    def enterNegationArg(self, ctx:css3Parser.NegationArgContext):
        pass

    # Exit a parse tree produced by css3Parser#negationArg.
    def exitNegationArg(self, ctx:css3Parser.NegationArgContext):
        pass


    # Enter a parse tree produced by css3Parser#goodOperator.
    def enterGoodOperator(self, ctx:css3Parser.GoodOperatorContext):
        pass

    # Exit a parse tree produced by css3Parser#goodOperator.
    def exitGoodOperator(self, ctx:css3Parser.GoodOperatorContext):
        pass


    # Enter a parse tree produced by css3Parser#badOperator.
    def enterBadOperator(self, ctx:css3Parser.BadOperatorContext):
        pass

    # Exit a parse tree produced by css3Parser#badOperator.
    def exitBadOperator(self, ctx:css3Parser.BadOperatorContext):
        pass


    # Enter a parse tree produced by css3Parser#goodProperty.
    def enterGoodProperty(self, ctx:css3Parser.GoodPropertyContext):
        pass

    # Exit a parse tree produced by css3Parser#goodProperty.
    def exitGoodProperty(self, ctx:css3Parser.GoodPropertyContext):
        pass


    # Enter a parse tree produced by css3Parser#badProperty.
    def enterBadProperty(self, ctx:css3Parser.BadPropertyContext):
        pass

    # Exit a parse tree produced by css3Parser#badProperty.
    def exitBadProperty(self, ctx:css3Parser.BadPropertyContext):
        pass


    # Enter a parse tree produced by css3Parser#knownRuleset.
    def enterKnownRuleset(self, ctx:css3Parser.KnownRulesetContext):
        pass

    # Exit a parse tree produced by css3Parser#knownRuleset.
    def exitKnownRuleset(self, ctx:css3Parser.KnownRulesetContext):
        pass


    # Enter a parse tree produced by css3Parser#unknownRuleset.
    def enterUnknownRuleset(self, ctx:css3Parser.UnknownRulesetContext):
        pass

    # Exit a parse tree produced by css3Parser#unknownRuleset.
    def exitUnknownRuleset(self, ctx:css3Parser.UnknownRulesetContext):
        pass


    # Enter a parse tree produced by css3Parser#declarationList.
    def enterDeclarationList(self, ctx:css3Parser.DeclarationListContext):
        pass

    # Exit a parse tree produced by css3Parser#declarationList.
    def exitDeclarationList(self, ctx:css3Parser.DeclarationListContext):
        pass


    # Enter a parse tree produced by css3Parser#knownDeclaration.
    def enterKnownDeclaration(self, ctx:css3Parser.KnownDeclarationContext):
        pass

    # Exit a parse tree produced by css3Parser#knownDeclaration.
    def exitKnownDeclaration(self, ctx:css3Parser.KnownDeclarationContext):
        pass


    # Enter a parse tree produced by css3Parser#unknownDeclaration.
    def enterUnknownDeclaration(self, ctx:css3Parser.UnknownDeclarationContext):
        pass

    # Exit a parse tree produced by css3Parser#unknownDeclaration.
    def exitUnknownDeclaration(self, ctx:css3Parser.UnknownDeclarationContext):
        pass


    # Enter a parse tree produced by css3Parser#prio.
    def enterPrio(self, ctx:css3Parser.PrioContext):
        pass

    # Exit a parse tree produced by css3Parser#prio.
    def exitPrio(self, ctx:css3Parser.PrioContext):
        pass


    # Enter a parse tree produced by css3Parser#value.
    def enterValue(self, ctx:css3Parser.ValueContext):
        pass

    # Exit a parse tree produced by css3Parser#value.
    def exitValue(self, ctx:css3Parser.ValueContext):
        pass


    # Enter a parse tree produced by css3Parser#expr.
    def enterExpr(self, ctx:css3Parser.ExprContext):
        pass

    # Exit a parse tree produced by css3Parser#expr.
    def exitExpr(self, ctx:css3Parser.ExprContext):
        pass


    # Enter a parse tree produced by css3Parser#knownTerm.
    def enterKnownTerm(self, ctx:css3Parser.KnownTermContext):
        pass

    # Exit a parse tree produced by css3Parser#knownTerm.
    def exitKnownTerm(self, ctx:css3Parser.KnownTermContext):
        pass


    # Enter a parse tree produced by css3Parser#unknownTerm.
    def enterUnknownTerm(self, ctx:css3Parser.UnknownTermContext):
        pass

    # Exit a parse tree produced by css3Parser#unknownTerm.
    def exitUnknownTerm(self, ctx:css3Parser.UnknownTermContext):
        pass


    # Enter a parse tree produced by css3Parser#badTerm.
    def enterBadTerm(self, ctx:css3Parser.BadTermContext):
        pass

    # Exit a parse tree produced by css3Parser#badTerm.
    def exitBadTerm(self, ctx:css3Parser.BadTermContext):
        pass


    # Enter a parse tree produced by css3Parser#function_.
    def enterFunction_(self, ctx:css3Parser.Function_Context):
        pass

    # Exit a parse tree produced by css3Parser#function_.
    def exitFunction_(self, ctx:css3Parser.Function_Context):
        pass


    # Enter a parse tree produced by css3Parser#dxImageTransform.
    def enterDxImageTransform(self, ctx:css3Parser.DxImageTransformContext):
        pass

    # Exit a parse tree produced by css3Parser#dxImageTransform.
    def exitDxImageTransform(self, ctx:css3Parser.DxImageTransformContext):
        pass


    # Enter a parse tree produced by css3Parser#hexcolor.
    def enterHexcolor(self, ctx:css3Parser.HexcolorContext):
        pass

    # Exit a parse tree produced by css3Parser#hexcolor.
    def exitHexcolor(self, ctx:css3Parser.HexcolorContext):
        pass


    # Enter a parse tree produced by css3Parser#number.
    def enterNumber(self, ctx:css3Parser.NumberContext):
        pass

    # Exit a parse tree produced by css3Parser#number.
    def exitNumber(self, ctx:css3Parser.NumberContext):
        pass


    # Enter a parse tree produced by css3Parser#percentage.
    def enterPercentage(self, ctx:css3Parser.PercentageContext):
        pass

    # Exit a parse tree produced by css3Parser#percentage.
    def exitPercentage(self, ctx:css3Parser.PercentageContext):
        pass


    # Enter a parse tree produced by css3Parser#dimension.
    def enterDimension(self, ctx:css3Parser.DimensionContext):
        pass

    # Exit a parse tree produced by css3Parser#dimension.
    def exitDimension(self, ctx:css3Parser.DimensionContext):
        pass


    # Enter a parse tree produced by css3Parser#unknownDimension.
    def enterUnknownDimension(self, ctx:css3Parser.UnknownDimensionContext):
        pass

    # Exit a parse tree produced by css3Parser#unknownDimension.
    def exitUnknownDimension(self, ctx:css3Parser.UnknownDimensionContext):
        pass


    # Enter a parse tree produced by css3Parser#any_.
    def enterAny_(self, ctx:css3Parser.Any_Context):
        pass

    # Exit a parse tree produced by css3Parser#any_.
    def exitAny_(self, ctx:css3Parser.Any_Context):
        pass


    # Enter a parse tree produced by css3Parser#unknownAtRule.
    def enterUnknownAtRule(self, ctx:css3Parser.UnknownAtRuleContext):
        pass

    # Exit a parse tree produced by css3Parser#unknownAtRule.
    def exitUnknownAtRule(self, ctx:css3Parser.UnknownAtRuleContext):
        pass


    # Enter a parse tree produced by css3Parser#unused.
    def enterUnused(self, ctx:css3Parser.UnusedContext):
        pass

    # Exit a parse tree produced by css3Parser#unused.
    def exitUnused(self, ctx:css3Parser.UnusedContext):
        pass


    # Enter a parse tree produced by css3Parser#block.
    def enterBlock(self, ctx:css3Parser.BlockContext):
        pass

    # Exit a parse tree produced by css3Parser#block.
    def exitBlock(self, ctx:css3Parser.BlockContext):
        pass


    # Enter a parse tree produced by css3Parser#nestedStatement.
    def enterNestedStatement(self, ctx:css3Parser.NestedStatementContext):
        pass

    # Exit a parse tree produced by css3Parser#nestedStatement.
    def exitNestedStatement(self, ctx:css3Parser.NestedStatementContext):
        pass


    # Enter a parse tree produced by css3Parser#groupRuleBody.
    def enterGroupRuleBody(self, ctx:css3Parser.GroupRuleBodyContext):
        pass

    # Exit a parse tree produced by css3Parser#groupRuleBody.
    def exitGroupRuleBody(self, ctx:css3Parser.GroupRuleBodyContext):
        pass


    # Enter a parse tree produced by css3Parser#supportsRule.
    def enterSupportsRule(self, ctx:css3Parser.SupportsRuleContext):
        pass

    # Exit a parse tree produced by css3Parser#supportsRule.
    def exitSupportsRule(self, ctx:css3Parser.SupportsRuleContext):
        pass


    # Enter a parse tree produced by css3Parser#supportsCondition.
    def enterSupportsCondition(self, ctx:css3Parser.SupportsConditionContext):
        pass

    # Exit a parse tree produced by css3Parser#supportsCondition.
    def exitSupportsCondition(self, ctx:css3Parser.SupportsConditionContext):
        pass


    # Enter a parse tree produced by css3Parser#supportsConditionInParens.
    def enterSupportsConditionInParens(self, ctx:css3Parser.SupportsConditionInParensContext):
        pass

    # Exit a parse tree produced by css3Parser#supportsConditionInParens.
    def exitSupportsConditionInParens(self, ctx:css3Parser.SupportsConditionInParensContext):
        pass


    # Enter a parse tree produced by css3Parser#supportsNegation.
    def enterSupportsNegation(self, ctx:css3Parser.SupportsNegationContext):
        pass

    # Exit a parse tree produced by css3Parser#supportsNegation.
    def exitSupportsNegation(self, ctx:css3Parser.SupportsNegationContext):
        pass


    # Enter a parse tree produced by css3Parser#supportsConjunction.
    def enterSupportsConjunction(self, ctx:css3Parser.SupportsConjunctionContext):
        pass

    # Exit a parse tree produced by css3Parser#supportsConjunction.
    def exitSupportsConjunction(self, ctx:css3Parser.SupportsConjunctionContext):
        pass


    # Enter a parse tree produced by css3Parser#supportsDisjunction.
    def enterSupportsDisjunction(self, ctx:css3Parser.SupportsDisjunctionContext):
        pass

    # Exit a parse tree produced by css3Parser#supportsDisjunction.
    def exitSupportsDisjunction(self, ctx:css3Parser.SupportsDisjunctionContext):
        pass


    # Enter a parse tree produced by css3Parser#supportsDeclarationCondition.
    def enterSupportsDeclarationCondition(self, ctx:css3Parser.SupportsDeclarationConditionContext):
        pass

    # Exit a parse tree produced by css3Parser#supportsDeclarationCondition.
    def exitSupportsDeclarationCondition(self, ctx:css3Parser.SupportsDeclarationConditionContext):
        pass


    # Enter a parse tree produced by css3Parser#generalEnclosed.
    def enterGeneralEnclosed(self, ctx:css3Parser.GeneralEnclosedContext):
        pass

    # Exit a parse tree produced by css3Parser#generalEnclosed.
    def exitGeneralEnclosed(self, ctx:css3Parser.GeneralEnclosedContext):
        pass


    # Enter a parse tree produced by css3Parser#url.
    def enterUrl(self, ctx:css3Parser.UrlContext):
        pass

    # Exit a parse tree produced by css3Parser#url.
    def exitUrl(self, ctx:css3Parser.UrlContext):
        pass


    # Enter a parse tree produced by css3Parser#var_.
    def enterVar_(self, ctx:css3Parser.Var_Context):
        pass

    # Exit a parse tree produced by css3Parser#var_.
    def exitVar_(self, ctx:css3Parser.Var_Context):
        pass


    # Enter a parse tree produced by css3Parser#calc.
    def enterCalc(self, ctx:css3Parser.CalcContext):
        pass

    # Exit a parse tree produced by css3Parser#calc.
    def exitCalc(self, ctx:css3Parser.CalcContext):
        pass


    # Enter a parse tree produced by css3Parser#calcSum.
    def enterCalcSum(self, ctx:css3Parser.CalcSumContext):
        pass

    # Exit a parse tree produced by css3Parser#calcSum.
    def exitCalcSum(self, ctx:css3Parser.CalcSumContext):
        pass


    # Enter a parse tree produced by css3Parser#calcProduct.
    def enterCalcProduct(self, ctx:css3Parser.CalcProductContext):
        pass

    # Exit a parse tree produced by css3Parser#calcProduct.
    def exitCalcProduct(self, ctx:css3Parser.CalcProductContext):
        pass


    # Enter a parse tree produced by css3Parser#calcValue.
    def enterCalcValue(self, ctx:css3Parser.CalcValueContext):
        pass

    # Exit a parse tree produced by css3Parser#calcValue.
    def exitCalcValue(self, ctx:css3Parser.CalcValueContext):
        pass


    # Enter a parse tree produced by css3Parser#fontFaceRule.
    def enterFontFaceRule(self, ctx:css3Parser.FontFaceRuleContext):
        pass

    # Exit a parse tree produced by css3Parser#fontFaceRule.
    def exitFontFaceRule(self, ctx:css3Parser.FontFaceRuleContext):
        pass


    # Enter a parse tree produced by css3Parser#knownFontFaceDeclaration.
    def enterKnownFontFaceDeclaration(self, ctx:css3Parser.KnownFontFaceDeclarationContext):
        pass

    # Exit a parse tree produced by css3Parser#knownFontFaceDeclaration.
    def exitKnownFontFaceDeclaration(self, ctx:css3Parser.KnownFontFaceDeclarationContext):
        pass


    # Enter a parse tree produced by css3Parser#unknownFontFaceDeclaration.
    def enterUnknownFontFaceDeclaration(self, ctx:css3Parser.UnknownFontFaceDeclarationContext):
        pass

    # Exit a parse tree produced by css3Parser#unknownFontFaceDeclaration.
    def exitUnknownFontFaceDeclaration(self, ctx:css3Parser.UnknownFontFaceDeclarationContext):
        pass


    # Enter a parse tree produced by css3Parser#keyframesRule.
    def enterKeyframesRule(self, ctx:css3Parser.KeyframesRuleContext):
        pass

    # Exit a parse tree produced by css3Parser#keyframesRule.
    def exitKeyframesRule(self, ctx:css3Parser.KeyframesRuleContext):
        pass


    # Enter a parse tree produced by css3Parser#keyframeBlock.
    def enterKeyframeBlock(self, ctx:css3Parser.KeyframeBlockContext):
        pass

    # Exit a parse tree produced by css3Parser#keyframeBlock.
    def exitKeyframeBlock(self, ctx:css3Parser.KeyframeBlockContext):
        pass


    # Enter a parse tree produced by css3Parser#keyframeSelector.
    def enterKeyframeSelector(self, ctx:css3Parser.KeyframeSelectorContext):
        pass

    # Exit a parse tree produced by css3Parser#keyframeSelector.
    def exitKeyframeSelector(self, ctx:css3Parser.KeyframeSelectorContext):
        pass


    # Enter a parse tree produced by css3Parser#viewport.
    def enterViewport(self, ctx:css3Parser.ViewportContext):
        pass

    # Exit a parse tree produced by css3Parser#viewport.
    def exitViewport(self, ctx:css3Parser.ViewportContext):
        pass


    # Enter a parse tree produced by css3Parser#counterStyle.
    def enterCounterStyle(self, ctx:css3Parser.CounterStyleContext):
        pass

    # Exit a parse tree produced by css3Parser#counterStyle.
    def exitCounterStyle(self, ctx:css3Parser.CounterStyleContext):
        pass


    # Enter a parse tree produced by css3Parser#fontFeatureValuesRule.
    def enterFontFeatureValuesRule(self, ctx:css3Parser.FontFeatureValuesRuleContext):
        pass

    # Exit a parse tree produced by css3Parser#fontFeatureValuesRule.
    def exitFontFeatureValuesRule(self, ctx:css3Parser.FontFeatureValuesRuleContext):
        pass


    # Enter a parse tree produced by css3Parser#fontFamilyNameList.
    def enterFontFamilyNameList(self, ctx:css3Parser.FontFamilyNameListContext):
        pass

    # Exit a parse tree produced by css3Parser#fontFamilyNameList.
    def exitFontFamilyNameList(self, ctx:css3Parser.FontFamilyNameListContext):
        pass


    # Enter a parse tree produced by css3Parser#fontFamilyName.
    def enterFontFamilyName(self, ctx:css3Parser.FontFamilyNameContext):
        pass

    # Exit a parse tree produced by css3Parser#fontFamilyName.
    def exitFontFamilyName(self, ctx:css3Parser.FontFamilyNameContext):
        pass


    # Enter a parse tree produced by css3Parser#featureValueBlock.
    def enterFeatureValueBlock(self, ctx:css3Parser.FeatureValueBlockContext):
        pass

    # Exit a parse tree produced by css3Parser#featureValueBlock.
    def exitFeatureValueBlock(self, ctx:css3Parser.FeatureValueBlockContext):
        pass


    # Enter a parse tree produced by css3Parser#featureType.
    def enterFeatureType(self, ctx:css3Parser.FeatureTypeContext):
        pass

    # Exit a parse tree produced by css3Parser#featureType.
    def exitFeatureType(self, ctx:css3Parser.FeatureTypeContext):
        pass


    # Enter a parse tree produced by css3Parser#featureValueDefinition.
    def enterFeatureValueDefinition(self, ctx:css3Parser.FeatureValueDefinitionContext):
        pass

    # Exit a parse tree produced by css3Parser#featureValueDefinition.
    def exitFeatureValueDefinition(self, ctx:css3Parser.FeatureValueDefinitionContext):
        pass


    # Enter a parse tree produced by css3Parser#ident.
    def enterIdent(self, ctx:css3Parser.IdentContext):
        pass

    # Exit a parse tree produced by css3Parser#ident.
    def exitIdent(self, ctx:css3Parser.IdentContext):
        pass


    # Enter a parse tree produced by css3Parser#ws.
    def enterWs(self, ctx:css3Parser.WsContext):
        pass

    # Exit a parse tree produced by css3Parser#ws.
    def exitWs(self, ctx:css3Parser.WsContext):
        pass



del css3Parser